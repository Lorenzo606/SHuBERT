from pathlib import Path
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Directory containing input files (e.g., mp4)")
    ap.add_argument("--pattern", default="*.mp4", help="Glob pattern (default: *.mp4)")
    ap.add_argument("--output_list", required=True, help="Output .list file path")
    args = ap.parse_args()

    input_dir = Path(args.input_dir).expanduser()
    out = Path(args.output_list).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob(args.pattern))
    if not files:
        raise SystemExit(f"No files found in {input_dir} with pattern {args.pattern}")

    out.write_text("\n".join(str(p.resolve()) for p in files) + "\n")
    print(f"Wrote {len(files)} paths -> {out}")

if __name__ == "__main__":
    main()
