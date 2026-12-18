"""Build a self-contained demo from the same assets used by the web server."""
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from submission_app.core import demo_catalog, read_json, verify_demo


def build():
    web = ROOT / "submission_app/web"
    html = (web / "index.html").read_text(encoding="utf-8")
    css = (web / "style.css").read_text(encoding="utf-8")
    js = (web / "app.js").read_text(encoding="utf-8")
    audio = {}
    for item in verify_demo():
        raw = (ROOT / "examples" / item["file"]).read_bytes()
        audio[item["file"]] = "data:audio/wav;base64," + base64.b64encode(raw).decode("ascii")
    data = dict(catalog=demo_catalog(), results=read_json(ROOT / "results/published.json"), audio=audio)
    examples = ROOT / "examples/downstream"
    data["downstream"] = {name: read_json(examples / (name + ".json")) for name in ("asr", "tts")}
    for path in examples.glob("*.wav"):
        audio["downstream/" + path.name] = "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")

    # Only the server version can process new inputs.
    start = html.index('<section id="infer"')
    html = html[:start] + html[html.index('<section id="asr"', start):]
    replacements = {
        '<button data-tab="infer">实际推理</button>': "",
        '<script src="/static/downstream.js"></script>': '<script>' + (web / "downstream.js").read_text(encoding="utf-8") + '</script>',
        '已生成案例 · 无需 GPU': '离线试听 · 无需联网或 GPU',
        '英语 GT-text 处理入口': '离线展示版 · 处理新录音请按 README 启动推理服务',
        'href="/examples/catalog.json"': '',
        'href="/api/results"': '',
        '<link rel="stylesheet" href="/static/style.css">': f"<style>{css}</style>",
        '<script src="/static/app.js"></script>': (
            f'<script id="demo-data" type="application/json">{payload}</script>\n'
            f'<script>{js}</script>'
        ),
    }
    for key, value in replacements.items():
        if html.count(key) != 1:
            raise ValueError(f"Unexpected template, check {key!r}")
        html = html.replace(key, value)
    return html


if __name__ == "__main__":
    output = ROOT / "demo.html"
    output.write_text(build(), encoding="utf-8", newline="\n")
    print(f"Offline page: {output} ({output.stat().st_size:,} bytes)")
