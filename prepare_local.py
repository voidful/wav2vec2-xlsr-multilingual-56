"""Check a multilingual speech CSV offline or prepare it for run_finetuning.py."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata

from speech_audio import RATE, input_tensor, read_mono


def read_manifest(path, languages=None):
    records = []
    seen = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        required = {"path", "language", "sentence", "split"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("expected columns path,language,sentence,split")
        for row in reader:
            line = reader.line_num
            if None in row or any(not (row.get(k) or "").strip() for k in required):
                raise ValueError(f"line {line}: missing value or extra fields (quote commas)")
            language = row["language"].strip()
            if languages is not None and language not in languages:
                expected = ", ".join(sorted(languages))
                raise ValueError(f"line {line}: unexpected language {language!r}, expected one of {expected}")
            split = row["split"].strip()
            if split not in {"train", "eval"}:
                raise ValueError(f"line {line}: split must be train or eval")
            text = unicodedata.normalize("NFC", " ".join(row["sentence"].split()))
            if "|" in text:
                raise ValueError(f"line {line}: | is reserved for the word boundary")
            source = (path.parent / row["path"]).resolve()
            try:
                audio = read_mono(source)
            except (RuntimeError, OSError, ValueError) as exc:
                raise ValueError(f"line {line}: cannot read {source.name}: {exc}") from exc
            fingerprint = hashlib.sha256(audio).digest()
            if fingerprint in seen:
                raise ValueError(f"line {line}: duplicate audio from line {seen[fingerprint]}")
            seen[fingerprint] = line
            # XLSR-53 front end has a 400-sample receptive field and 320-sample stride.
            steps = max(0, (len(audio) - 400) // 320 + 1)
            minimum = len(text) + sum(a == b for a, b in zip(text, text[1:]))
            if steps < minimum:
                raise ValueError(f"line {line}: only {steps} CTC frames for at least {minimum} steps")
            records.append(dict(source=source, language=language, target_text=text,
                                split=split, voice_len=len(audio), line=line))
    if not records:
        raise ValueError("manifest has no examples")
    return records


def vocabulary(records):
    tokens = {"[PAD]": 0, "[UNK]": 1, "|": 2}
    chars = set("".join(row["target_text"] for row in records if row["split"] == "train"))
    for char in sorted(chars - {" "}):
        tokens[char] = len(tokens)
    for row in records:
        unseen = sorted(set(row["target_text"]) - chars - {" "})
        if unseen:
            raise ValueError(f"line {row['line']}: characters absent from train: {''.join(unseen)!r}")
    return tokens


def export(records, tokens, folder):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor

    processor_dir = folder / "processor"
    processor_dir.mkdir()
    vocab_path = processor_dir / "vocab.json"
    vocab_path.write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")
    tokenizer = Wav2Vec2CTCTokenizer(str(vocab_path), unk_token="[UNK]", pad_token="[PAD]",
                                    bos_token=None, eos_token=None, word_delimiter_token="|")
    processor = Wav2Vec2Processor(
        feature_extractor=Wav2Vec2FeatureExtractor(sampling_rate=RATE, return_attention_mask=True),
        tokenizer=tokenizer,
    )
    processor.save_pretrained(str(processor_dir))
    (folder / "inputs").mkdir()
    splits = {"train": [], "eval": []}
    for i, row in enumerate(records):
        relative = f"inputs/{i:08d}.pt"
        tensor = input_tensor(row["source"], processor)
        torch.save(tensor, folder / relative)
        text = row["target_text"]
        labels = tokenizer(text, add_special_tokens=False).input_ids
        if tokenizer.decode(labels, group_tokens=False) != text:
            raise ValueError(f"line {row['line']}: labels do not decode to the transcript")
        splits[row["split"]].append(dict(path=relative, language=row["language"], target_text=text,
                                        labels=labels, voice_len=tensor.numel(), sampling_rate=RATE))
    for split, rows in splits.items():
        pq.write_table(pa.Table.from_pylist(rows), folder / f"multi.{split}.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="UTF-8 CSV with path,language,sentence,split")
    parser.add_argument("--languages", nargs="+", metavar="TAG",
                        help="accept only these exact language labels in both train and eval")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="read and validate without writing files")
    action.add_argument("--output", type=Path, help="new folder for processor, tensors and Parquet")
    args = parser.parse_args()
    try:
        if args.output and args.output.exists():
            raise ValueError(f"{args.output} already exists, choose a new directory")
        records = read_manifest(args.csv, args.languages)
        counts = Counter((row["split"], row["language"]) for row in records)
        for (split, language), count in sorted(counts.items()):
            print(split, language, count)
        if not any(row["split"] == "train" for row in records):
            raise ValueError("include at least one train example")
        tokens = vocabulary(records)
        print(f"{len(records)} clips, {len(tokens)} vocabulary entries, mono {RATE} Hz")
        if not any(row["split"] == "eval" for row in records):
            if args.output:
                raise ValueError("include a separate eval recording before export")
            print("Add a separate eval recording before export.")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent) as tmp:
                export(records, tokens, Path(tmp))
                Path(tmp).rename(args.output)
            print(f"Wrote {args.output} (start the trainer from this directory)")
    except (OSError, ValueError, ImportError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
