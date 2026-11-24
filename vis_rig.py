"""VisRig - start the app:  python vis_rig.py   (self-test: --selftest out.txt)"""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from visrig.gui.main import main
    sys.exit(main())
