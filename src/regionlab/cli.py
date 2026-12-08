"""RegionLab launcher.

The theme lives only in app/.streamlit/config.toml, which Streamlit reads as
script-level config from any working folder. Environment variables override
config files, so this launcher sets no STREAMLIT_THEME_* variables.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    argv=sys.argv[1:] if argv is None else list(argv)
    if argv[:1]==['segment']:  # full-resolution runs have their own options
        from .batch import main as segment
        return segment(argv[1:])
    parser=argparse.ArgumentParser(description='RegionLab — image annotation and dataset preparation',
                                   epilog='regionlab segment --help: segment images at full resolution')
    parser.add_argument('command', nargs='?',default='app',choices=['app'])
    parser.add_argument('--port',type=int,default=8501)
    parser.add_argument('--headless',action='store_true')
    args=parser.parse_args(argv)
    app=Path(__file__).parent/'app'/'streamlit_app.py'
    env=os.environ.copy()
    env.update(STREAMLIT_BROWSER_GATHER_USAGE_STATS='false',
               STREAMLIT_SERVER_ADDRESS='127.0.0.1',STREAMLIT_SERVER_SHOW_EMAIL_PROMPT='false')
    return subprocess.call([sys.executable,'-m','streamlit','run',str(app),'--server.port',str(args.port),
                            '--server.headless',str(args.headless).lower()],env=env)

if __name__=='__main__':
    raise SystemExit(main())
