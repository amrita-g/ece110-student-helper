

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", help=f"any of {CONFIGS} (default: all)")
    parser.add_argument("--limit", type=int, help="only the first N questions (quick test)")
    parser.add_argument("--rerun", action="store_true", help="redo configurations that already have results")
    parser.add_argument("--summary", action="store_true", help="only rebuild the summary from saved results")
    args = parser.parse_args()

    out_dir = OUT_DIR / "quick_test" if args.limit else OUT_DIR   # quick tests never overwrite real results
    if not args.summary:
        unknown = [c for c in args.configs if c not in CONFIGS]
        if unknown:
            raise SystemExit(f"Unknown configuration(s) {unknown}. Choose from: {CONFIGS}")
        rows = [json.loads(line) for line in TEST_FILE.open(encoding="utf-8") if line.strip()]
        rows = rows[:args.limit] if args.limit else rows
        qwen, searcher = Qwen(), Searcher("sections")   # loaded once, shared by every configuration
        for name in args.configs or CONFIGS:
            if (out_dir / f"{name}.csv").exists() and not args.rerun and not args.limit:
                print(f"{name}: already done (use --rerun to redo; your human_pass notes would be lost)")
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            logger = logging.getLogger("assistant")
            previous_level = logger.level
            with closing(logging.FileHandler(out_dir / f"{name}_diagnostics.log", mode="w", encoding="utf-8")) as handler:
                logger.addHandler(handler)
                logger.setLevel(logging.DEBUG)
                try:
                    run(name, rows, out_dir, qwen, searcher)
                finally:
                    logger.removeHandler(handler)
                    logger.setLevel(previous_level)
        qwen.stop()
    summarize(out_dir)


if __name__ == "__main__":
    main()
