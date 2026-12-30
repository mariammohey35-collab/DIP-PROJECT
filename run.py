"""GUI: python run.py    Command line: python run.py --evaluate [image]"""
import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["--evaluate"]:
        from src.main import main
        main(sys.argv[2:])
    else:
        from gui import main
        main()
