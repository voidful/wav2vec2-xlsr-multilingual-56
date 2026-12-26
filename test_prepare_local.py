import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from prepare_local import export, read_manifest, vocabulary
from speech_audio import read_mono


class LocalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "clips.csv"
        self.rows = []
        for i, rate in enumerate((8000, 16000, 22050, 44100, 48000)):
            name = f"{i}/clip.wav"
            (self.root / name).parent.mkdir()
            signal = 0.1 * np.sin(2 * np.pi * (200 + i * 50) * np.arange(rate) / rate)
            sf.write(self.root / name, np.column_stack((signal, signal / 2)), rate)
            self.rows.append([name, "zh-TW", "你好", "train" if i < 4 else "eval"])

    def read(self, rows):
        with self.path.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["path", "language", "sentence", "split"])
            writer.writerows(rows)
        return read_manifest(self.path)

    def test_optional_language_filter_for_both_splits(self):
        self.rows[0][1] = "en"
        self.read(self.rows)
        self.assertEqual(len(read_manifest(self.path, ["en", "zh-TW"])), 5)
        with self.assertRaisesRegex(ValueError, "line 2: unexpected language 'en'"):
            read_manifest(self.path, ["zh-TW"])
        self.rows[-1][1] = "zh_TW"
        self.assertEqual(self.read(self.rows)[-1]["language"], "zh_TW")
        with self.assertRaisesRegex(ValueError, "line 6: unexpected language 'zh_TW'"):
            read_manifest(self.path, ["en", "zh-TW"])

    def test_rates_filenames_and_downmix(self):
        records = self.read(self.rows)
        self.assertEqual(len(records), 5)
        for row in records:
            self.assertEqual(row["voice_len"], 16000)
            self.assertAlmostEqual(float(read_mono(row["source"]).max()), .075, places=3)

    def test_duplicate_across_splits(self):
        duplicate = ["copy.wav", "zh-TW", "嗨", "eval"]
        (self.root / "copy.wav").write_bytes((self.root / self.rows[0][0]).read_bytes())
        with self.assertRaisesRegex(ValueError, "line 7: duplicate audio from line 2"):
            self.read(self.rows + [duplicate])

    def test_vocabulary_uses_only_train(self):
        records = self.read(self.rows)
        self.assertEqual(vocabulary(records), {"[PAD]": 0, "[UNK]": 1, "|": 2, "你": 3, "好": 4})
        records[-1]["target_text"] = "嗨"
        with self.assertRaisesRegex(ValueError, "absent from train"):
            vocabulary(records)

    def test_bad_input_and_repeated_labels(self):
        for index, value in ((0, "missing.wav"), (1, " "), (2, "|"), (3, "test"), (2, "哈" * 26)):
            row = self.rows[0].copy()
            row[index] = value
            with self.assertRaisesRegex(ValueError, "line 2"):
                self.read([row])

    def test_real_examples(self):
        records = read_manifest(Path(__file__).parent / "examples" / "clips.csv")
        self.assertEqual({(r["language"], r["split"]) for r in records},
                         {(lang, split) for lang in ["en", "zh-TW"] for split in ["train", "eval"]})
        self.assertIn("安", vocabulary(records))

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "pyarrow", "transformers")),
                         "optional export dependencies")
    def test_export_round_trip(self):
        import pyarrow.parquet as pq
        import torch
        from transformers import Wav2Vec2Processor

        rows = read_manifest(Path(__file__).parent / "examples" / "clips.csv")
        export(rows, vocabulary(rows), self.root)
        proc = Wav2Vec2Processor.from_pretrained(str(self.root / "processor"), local_files_only=True)
        for split in ("train", "eval"):
            saved = pq.read_table(self.root / f"multi.{split}.parquet").to_pylist()
            self.assertEqual(len(saved), 2)
            for row in saved:
                values = torch.load(self.root / row["path"], weights_only=True)
                self.assertEqual(values.shape, (row["voice_len"],))
                self.assertEqual(proc.decode(row["labels"], group_tokens=False), row["target_text"])
