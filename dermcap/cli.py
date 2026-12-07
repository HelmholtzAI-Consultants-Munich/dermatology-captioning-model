from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config


def _read(path: Path):
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def cmd_split(args):
    from .data.dedup import deduplicate, perceptual_hash
    from .data.splits import append_out_of_domain, split_pool

    config = Config.load(args.config)
    images = sorted(p for p in config.path_for("paths.images").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    ids = [p.stem for p in images]
    partitions = split_pool(ids, tuple(config.get("data.split_fractions")),
                            seed=config.get("data.split_seed", 0))
    hashes = {p.stem: perceptual_hash(p) for p in images}
    partitions, dropped = deduplicate(partitions, hashes,
                                      threshold=config.get("data.dedup_threshold", 5))
    out = config.path_for("paths.splits")
    out.mkdir(parents=True, exist_ok=True)
    for name, members in partitions.items():
        (out / f"{name}.json").write_text(json.dumps(sorted(members), indent=2))
    print(f"{sum(len(v) for v in partitions.values())} images kept, {len(dropped)} removed")
    for name, members in partitions.items():
        print(f"  {name}: {len(members)}")


def cmd_caption(args):
    from .data.synthetic import caption_many

    config = Config.load(args.config)
    root = config.path_for("paths.images")
    ids = _read(config.path_for("paths.splits") / f"{args.split}.json")
    images = {key: next(root.glob(f"{key}.*")) for key in ids}
    out = caption_many(images, config.get("model.supervising"),
                       config.path_for("paths.captions"))
    print(f"captions written to {out}")


def cmd_train(args):
    from .model.train import TrainingConfig, train

    config = Config.load(args.config)
    settings = TrainingConfig(
        base_model=config.get("model.base"),
        train_json=Path(args.train),
        image_root=config.path_for("paths.images"),
        output_dir=config.path_for("paths.checkpoints") / args.name,
        init_from=Path(args.init_from) if args.init_from else None,
        epochs=args.epochs or config.get("training.epochs"),
        seed=args.seed if args.seed is not None else config.get("training.seed"),
    )
    print(f"checkpoints under {train(settings)}")


def cmd_evaluate(args):
    from .model.dataset import CaptionDataset
    from .model.evaluate import evaluate, generate, load_for_inference, write

    config = Config.load(args.config)
    model, processor = load_for_inference(
        config.get("model.base"), checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        merged_model=args.merged_model, four_bit=args.four_bit)
    dataset = CaptionDataset(Path(args.data), config.path_for("paths.images"))
    predictions = generate(model, processor, dataset,
                           batch_size=config.get("evaluation.batch_size", 4),
                           max_new_tokens=config.get("evaluation.max_new_tokens", 1000))
    results = evaluate(predictions, backend=config.get("metric.backend", "minilm"))
    out = config.path_for("paths.results") / f"{args.name}.json"
    write({"predictions": predictions, **results}, out)
    print(f"Concept Match {results['concept_match']:.4f} over {results['n']} captions")
    print(f"tags balanced in {results['tags_balanced']}/{results['n']}")


def cmd_score(args):
    from .metrics import score_batch

    config = Config.load(args.config)
    records = _read(Path(args.predictions))
    scores = score_batch([r["prediction"] for r in records],
                         [r["reference"] for r in records],
                         backend=config.get("metric.backend", "minilm"))
    print(f"Concept Match {sum(scores) / len(scores):.4f} over {len(scores)} captions")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dermcap", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML configuration file")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("split", help="partition and deduplicate the pool").set_defaults(func=cmd_split)

    p = sub.add_parser("caption", help="caption images with the supervising model")
    p.add_argument("--split", default="train")
    p.set_defaults(func=cmd_caption)

    p = sub.add_parser("train", help="run one fine-tuning stage")
    p.add_argument("--train", required=True, help="JSON file of image and caption records")
    p.add_argument("--name", required=True, help="name for the checkpoint directory")
    p.add_argument("--init-from", default=None, help="checkpoint to start from")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="caption a split and score it")
    p.add_argument("--data", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--merged-model", default=None)
    p.add_argument("--four-bit", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("score", help="score an existing prediction file")
    p.add_argument("--predictions", required=True)
    p.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
