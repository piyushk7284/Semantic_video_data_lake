"""Visual identity (kept from the original Streamlit UI): obsidian canvas, indigo brand, emerald match."""
import streamlit as st

CANVAS, SURFACE, SURFACE_ALT = "#0a0b0e", "#13151b", "#181b24"
BORDER, BORDER_LIGHT = "#20232d", "#2d3345"
BRAND, EMERALD, AMBER = "#4f46e5", "#10b981", "#f59e0b"
TEXT, TEXT2, MUTED = "#f8fafc", "#94a3b8", "#64748b"

CSS = f"""
<style>
html, body, [data-testid="stAppViewContainer"], .main {{background:{CANVAS}!important;color:{TEXT};
 font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif!important}}
header[data-testid="stHeader"] {{display:none}} #MainMenu, footer {{display:none}}
.block-container {{padding:1rem 2rem 4rem!important;max-width:1180px!important}}
::-webkit-scrollbar {{width:6px;height:6px}} ::-webkit-scrollbar-thumb {{background:{BORDER};border-radius:3px}}
.bl-brand {{font-size:29px;font-weight:800;letter-spacing:-1.2px;color:#fff;padding:0;white-space:nowrap;line-height:1.1;display:flex;align-items:center;gap:10px}}
.bl-brand i {{display:inline-block;width:26px;height:26px;border-radius:8px;background:linear-gradient(135deg,{BRAND},#06b6d4);box-shadow:0 0 16px rgba(79,70,229,.55)}}
.bl-avatar {{width:34px;height:34px;border-radius:50%;background:#dc2626;color:#fff;font-weight:700;font-size:14px;display:flex;align-items:center;justify-content:center;margin-left:auto}}
.bl-stat {{background:{SURFACE};border:1px solid {BORDER};border-radius:10px;padding:12px 16px}}
.bl-stat small {{color:{MUTED};font-size:12px}} .bl-stat b {{display:block;font-size:26px;color:#fff;margin:2px 0}}
.bl-stat span {{font-size:12px;color:{TEXT2}}}
.bl-hero {{font-size:30px;font-weight:700;letter-spacing:-.6px;margin:26px 0 12px}}
.bl-ov {{font-size:14px;font-weight:600;margin:18px 0 8px;color:{TEXT}}}
.st-key-searchbox {{background:{SURFACE};border:1px solid {BORDER_LIGHT};border-radius:16px;padding:8px 10px 6px}}
.st-key-searchbox [data-testid="stChatInput"] {{border:0!important;background:transparent!important}}
.st-key-searchbox .stButton>button, .st-key-searchbox [data-testid="stPopover"]>button {{background:transparent;border:0;color:{TEXT2};font-size:13px}}
.st-key-navwrap [data-testid="stButtonGroup"] button {{font-size:14px}}
.bl-pbar {{height:4px;background:{BORDER};border-radius:2px;overflow:hidden;margin-top:6px}}
.bl-pbar div {{height:100%;background:{BRAND}}}
.bl-pill {{display:inline-block;font-size:12px;color:{TEXT2};background:{SURFACE_ALT};border:1px solid {BORDER_LIGHT};border-radius:999px;padding:3px 12px;margin:2px 6px 2px 0}}
.bl-card {{background:{SURFACE};border:1px solid {BORDER};border-radius:10px;overflow:hidden;margin-bottom:6px}}
.bl-card:hover {{border-color:{BORDER_LIGHT}}}
.bl-thumb {{width:100%;aspect-ratio:16/9;object-fit:cover;display:block;background:#000}}
.bl-body {{padding:10px 12px 8px}}
.bl-title {{font-size:13.5px;font-weight:600;color:{TEXT};white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.bl-sub {{font-size:12px;color:{TEXT2};margin-top:4px;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}}
.bl-chip {{display:inline-block;font-size:11px;font-weight:600;padding:2px 8px;border-radius:5px;margin:0 4px 4px 0;
 background:{SURFACE_ALT};border:1px solid {BORDER_LIGHT};color:{TEXT2}}}
.bl-chip.ok {{background:rgba(16,185,129,.16);border-color:rgba(16,185,129,.35);color:{EMERALD}}}
.bl-chip.warn {{background:rgba(245,158,11,.14);border-color:rgba(245,158,11,.35);color:{AMBER}}}
.bl-chip.brand {{background:rgba(79,70,229,.16);border-color:rgba(79,70,229,.4);color:#a5b4fc}}
.bl-h {{font-size:13px;font-weight:600;color:{TEXT2};text-transform:uppercase;letter-spacing:.06em;margin:22px 0 10px}}
.bl-h b {{color:{MUTED};font-weight:500;margin-left:6px}}
.bl-empty {{color:{MUTED};font-size:14px;padding:40px 0;text-align:center}}
.stButton>button {{border-radius:8px;border:1px solid {BORDER_LIGHT};background:{SURFACE_ALT};color:{TEXT};font-size:13px}}
.stButton>button:hover {{border-color:{BRAND};color:#fff}}
.stButton>button[kind="primary"] {{background:{BRAND};border-color:{BRAND}}}
[data-testid="stChatMessage"] {{background:transparent}}
iframe {{border-radius:10px}}
</style>"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def chip(text: str, kind: str = "") -> str:
    import html
    return f'<span class="bl-chip {kind}">{html.escape(str(text))}</span>'


def card(thumb_url: str, title: str, chips: str = "", sub: str = "", meta: str = "", frac: float | None = None) -> str:
    import html
    img = f'<img class="bl-thumb" loading="lazy" src="{thumb_url}">' if thumb_url else '<div class="bl-thumb"></div>'
    s = f'<div class="bl-sub">{html.escape(sub)}</div>' if sub else ""
    if meta:
        s += f'<div class="bl-sub" style="-webkit-line-clamp:2">{meta}</div>'
    if frac is not None:
        s += f'<div class="bl-pbar"><div style="width:{frac * 100:.0f}%"></div></div>'
    return (f'<div class="bl-card">{img}<div class="bl-body"><div class="bl-title">{html.escape(title)}</div>'
            f'<div style="margin-top:6px">{chips}</div>{s}</div></div>')
