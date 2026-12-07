"""方案设计器专用入口（打包 exe 用）：等于 python -m sim.app --wizard。"""
import sys

from sim.app import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--wizard"] + sys.argv[1:]
    main()
