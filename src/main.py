"""Command line use: python -m src.main [image]"""
import sys
from pathlib import Path

from . import detection, explanation as expl, feature_extraction, preprocessing


def main(args=None):
    args = sys.argv[1:] if args is None else args
    try:
        model, text = detection.train_and_evaluate()
        print(text)
        if args:
            p = Path(args[0])
            gray = preprocessing.read_gray(p)
            rgb = preprocessing.read_rgb(p)
            stages, features = feature_extraction.analyse(gray)
            label, modality, d = model.predict(features)
            data = model.explain(features, label, modality)
            print(f"\n{p.name}: {label} ({modality}), distances {d}")
            print("\nWhy is this image " + ("Fake?" if label == "FAKE"
                                            else "Classified as Real?"))
            for item in data["ranked"][:3]:
                print(f"  {item['feature']}: {item['value']:.3f} "
                      f"(REAL ref {item['real_ref']:.3f}, FAKE ref {item['fake_ref']:.3f}), "
                      f"contribution {item['contribution']:+.3f}")
            report, _ = model.find_regions(stages, label, modality)
            print("\nSuspicious-region analysis:")
            print(expl.format_region_report(report, rgb.shape[1], rgb.shape[0]))
            for reason in model.warnings(features, preprocessing.is_colour(p)):
                print("UNSUPPORTED / UNRELIABLE:", reason)
    except Exception as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
