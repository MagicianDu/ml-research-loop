"""启动本机网页：python -m lib.graph_loop"""

from __future__ import annotations

import argparse
import webbrowser

from .server import serve


def main():
    p = argparse.ArgumentParser(description="启动 Research Loop 网页，只在这台电脑上使用。")
    p.add_argument("--home", default="~/ResearchLoop", help="项目存放的文件夹")
    p.add_argument("--port", type=int, default=8760)
    p.add_argument("--quiet", action="store_true", help="不自动打开浏览器")
    a = p.parse_args()
    server = serve(a.home, a.port)
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Research Loop 已启动：{address}  （按 Ctrl+C 结束）", flush=True)
    if not a.quiet:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
