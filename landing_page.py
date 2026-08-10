"""Visual-only public landing page for the PocketQuant authentication gate."""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st


LANDING_CSS = r"""
<style>
:root {
  --landing-ink:#101114; --landing-muted:#6f727a; --landing-line:rgba(16,17,20,.105);
  --landing-blue:#5065f5; --landing-violet:#9963e9; --landing-cyan:#28bfcb;
}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stSidebar"]{display:none!important}
.stApp{color:var(--landing-ink);font-family:Inter,ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:
  radial-gradient(circle at 9% 0%,rgba(80,101,245,.10),transparent 30rem),
  radial-gradient(circle at 93% 11%,rgba(40,191,203,.09),transparent 27rem),#fbfbfc}
[data-testid="stAppViewContainer"]>.main .block-container{width:min(100%,1440px);max-width:1440px;padding:1.15rem 2.25rem 2.6rem}
.pq-land-nav{display:flex;align-items:center;justify-content:space-between;min-height:58px;margin-bottom:3.25rem}
.pq-land-brand{display:inline-flex;align-items:center;gap:11px;color:#111216;font-size:17px;font-weight:760;letter-spacing:-.025em}
.pq-land-mark{position:relative;width:30px;height:30px;border-radius:9px;background:#111216;box-shadow:0 8px 24px rgba(16,17,20,.16)}
.pq-land-mark:before{content:"";position:absolute;inset:7px;border:2px solid #fff;border-top-color:var(--landing-cyan);border-right-color:var(--landing-violet);transform:rotate(45deg)}
.pq-land-links{display:flex;align-items:center;gap:23px;font-size:13px}.pq-land-links a,.pq-land-footer a{color:#62656d;text-decoration:none;transition:color .15s ease}.pq-land-links a:hover,.pq-land-footer a:hover{color:#111216}
.pq-land-copy{max-width:730px;padding:.4rem 1.8rem .4rem 0}.pq-land-eyebrow{display:inline-flex;align-items:center;gap:9px;margin-bottom:1.35rem;color:#4a4d55;font-size:12px;font-weight:720;letter-spacing:.08em;text-transform:uppercase}
.pq-land-dot{width:7px;height:7px;border-radius:50%;background:linear-gradient(135deg,var(--landing-blue),var(--landing-cyan));box-shadow:0 0 0 5px rgba(80,101,245,.08)}
.pq-land-copy h1{max-width:700px;margin:0;color:#0d0e11;font-size:clamp(3.15rem,5.3vw,5.7rem);line-height:.96;letter-spacing:-.067em;font-weight:760}
.pq-land-gradient{color:transparent;background:linear-gradient(102deg,#3449e9 4%,#8959e5 51%,#14aebe 98%);-webkit-background-clip:text;background-clip:text}
.pq-land-copy p{max-width:650px;margin:1.55rem 0 0;color:var(--landing-muted);font-size:clamp(1rem,1.4vw,1.18rem);line-height:1.68;letter-spacing:-.012em}
.pq-land-pills{display:flex;flex-wrap:wrap;gap:8px;margin-top:1.75rem}.pq-land-pill{display:inline-flex;align-items:center;gap:7px;padding:8px 11px;border:1px solid var(--landing-line);border-radius:999px;background:rgba(255,255,255,.64);color:#4b4e56;font-size:12px;font-weight:620;backdrop-filter:blur(10px)}
.pq-land-pill:before{content:"";width:5px;height:5px;border-radius:50%;background:#6c71ef}
.st-key-pq_landing_auth_card{max-width:450px;margin-left:auto;padding:1.45rem 1.5rem 1.25rem;border:1px solid rgba(16,17,20,.11);border-radius:22px;background:rgba(255,255,255,.86);box-shadow:0 24px 80px rgba(25,29,45,.10),0 2px 8px rgba(25,29,45,.04);backdrop-filter:blur(22px)}
.pq-auth-kicker{margin-bottom:7px;color:#777a82;font-size:11px;font-weight:720;letter-spacing:.075em;text-transform:uppercase}.pq-auth-title{margin:0;color:#111216;font-size:24px;font-weight:740;letter-spacing:-.035em}.pq-auth-copy{margin:8px 0 18px;color:#777a82;font-size:13px;line-height:1.55}
.pq-auth-note{display:flex;align-items:center;justify-content:center;gap:6px;margin-top:2px;color:#90939a;font-size:10.5px}.pq-auth-lock{width:7px;height:7px;border:1.5px solid #92959c;border-radius:2px}
.st-key-pq_reload_auth_controls button{min-height:31px!important;margin-top:7px!important;border:0!important;background:transparent!important;color:#777a82!important;box-shadow:none!important;font-size:11px!important;font-weight:570!important}.st-key-pq_reload_auth_controls button:hover{color:#202126!important;background:#f5f5f6!important}
.pq-preview{position:relative;margin-top:5.3rem;padding:10px;border:1px solid rgba(16,17,20,.12);border-radius:24px;background:rgba(255,255,255,.76);box-shadow:0 36px 110px rgba(33,38,60,.11),0 3px 10px rgba(33,38,60,.04)}
.pq-preview-label{position:absolute;top:-27px;left:4px;color:#8c8f97;font-size:10px;font-weight:680;letter-spacing:.08em;text-transform:uppercase}.pq-window{overflow:hidden;min-height:620px;border:1px solid #e4e5e8;border-radius:17px;background:#f7f7f8}
.pq-topbar{display:grid;grid-template-columns:210px 1fr auto;align-items:center;height:58px;padding:0 18px;border-bottom:1px solid #e6e7e9;background:rgba(255,255,255,.97)}
.pq-mini-brand{display:flex;align-items:center;gap:8px;font-size:13px;font-weight:720}.pq-mini-mark{width:21px;height:21px;border-radius:6px;background:linear-gradient(140deg,#475bef,#9a65e9 55%,#2ccbd0)}
.pq-tabs{display:flex;justify-content:center;gap:4px}.pq-tab{padding:7px 11px;border-radius:8px;color:#747780;font-size:10px;font-weight:620}.pq-tab.active{color:#16171a;background:#efeff1}.pq-account{width:26px;height:26px;border:1px solid #dddfe3;border-radius:50%;background:#f5f5f6}
.pq-app-layout{display:grid;grid-template-columns:210px 1fr;min-height:562px}.pq-mini-side{padding:18px 13px;border-right:1px solid #e6e7e9;background:#fbfbfc}.pq-mini-new{padding:10px 11px;border:1px solid #e0e1e4;border-radius:9px;color:#34363b;background:#fff;font-size:10px;font-weight:660}
.pq-side-label{margin:20px 8px 8px;color:#a0a2a8;font-size:8px;font-weight:720;letter-spacing:.09em;text-transform:uppercase}.pq-project{margin:3px 0;padding:9px 8px;border-radius:8px;color:#6e7179;font-size:9px}.pq-project.active{color:#282a30;background:#f0f0f2;font-weight:640}
.pq-mini-main{padding:23px;background:#fff}.pq-mini-heading{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:18px}.pq-mini-heading h3{margin:0;color:#18191d;font-size:16px;letter-spacing:-.025em}.pq-mini-heading p{margin:5px 0 0;color:#96989e;font-size:9px}.pq-status{padding:6px 9px;border-radius:999px;color:#58605e;background:#eef4f2;font-size:8px;font-weight:680}
.pq-preview-grid{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(270px,.8fr);gap:14px}.pq-mini-card{border:1px solid #e5e6e8;border-radius:13px;background:#fff}.pq-mini-cardhead{display:flex;justify-content:space-between;align-items:center;padding:13px 14px 10px;color:#72757d;font-size:8px;font-weight:700;letter-spacing:.075em;text-transform:uppercase}
.pq-chart{height:238px;padding:3px 12px 12px}.pq-chart svg{width:100%;height:100%}.pq-metrics{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid #ececee}.pq-metric{padding:12px 13px;border-right:1px solid #ececee}.pq-metric:last-child{border-right:0}.pq-metric span{display:block;color:#9a9ca2;font-size:7px;font-weight:680;letter-spacing:.06em;text-transform:uppercase}.pq-metric strong{display:block;margin-top:4px;color:#282a2f;font-size:13px;font-weight:690}
.pq-chat{padding:13px}.pq-message{margin-bottom:11px;padding:10px 11px;border-radius:10px;color:#565960;background:#f5f5f6;font-size:9px;line-height:1.55}.pq-message.user{margin-left:22px;color:#fff;background:#23252a}.pq-code{padding:10px 11px;border:1px solid #e7e7ea;border-radius:9px;color:#73767d;background:#fafafa;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:7.5px;line-height:1.65}.pq-mini-disclaimer{margin:11px 2px 0;color:#aaaeb4;font-size:7.5px}
.pq-value-strip{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;margin-top:2.25rem;overflow:hidden;border:1px solid var(--landing-line);border-radius:17px;background:var(--landing-line)}.pq-value{min-height:145px;padding:22px;background:rgba(255,255,255,.84)}.pq-value-index{color:#9699a1;font-size:10px;font-weight:700}.pq-value strong{display:block;margin-top:20px;color:#222328;font-size:14px;letter-spacing:-.02em}.pq-value p{margin:7px 0 0;color:#777a82;font-size:11px;line-height:1.5}
.pq-land-footer{display:flex;justify-content:space-between;align-items:center;gap:20px;padding:2.2rem 2px .4rem;color:#979aa1;font-size:10px}.pq-footer-links{display:flex;flex-wrap:wrap;gap:17px}
@media(max-width:980px){[data-testid="stAppViewContainer"]>.main .block-container{padding:1rem 1.15rem 2rem}.pq-land-nav{margin-bottom:1.6rem}.pq-land-copy{padding:0 0 1.4rem}.pq-land-copy h1{font-size:clamp(3rem,11vw,5.3rem)}.st-key-pq_landing_auth_card{max-width:none;margin:0}.pq-preview{margin-top:3.8rem}.pq-preview-grid{grid-template-columns:1fr}.pq-value-strip{grid-template-columns:repeat(2,1fr)}}
@media(max-width:680px){.pq-land-links a:nth-child(-n+2){display:none}.pq-topbar{grid-template-columns:1fr auto}.pq-tabs{display:none}.pq-app-layout{grid-template-columns:1fr}.pq-mini-side{display:none}.pq-window{min-height:510px}.pq-mini-main{padding:15px}.pq-chart{height:195px}.pq-value-strip{grid-template-columns:1fr}.pq-value{min-height:118px}.pq-land-footer{align-items:flex-start;flex-direction:column}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;transition:none!important;animation:none!important}}
</style>
"""


PREVIEW_HTML = r"""
<section class="pq-preview" aria-label="PocketQuant interface preview">
 <div class="pq-preview-label">Interface preview · illustrative values</div>
 <div class="pq-window">
  <div class="pq-topbar">
   <div class="pq-mini-brand"><span class="pq-mini-mark"></span>PocketQuant</div>
   <div class="pq-tabs"><span class="pq-tab active">Natural Language</span><span class="pq-tab">DSL Coding</span><span class="pq-tab">Research</span><span class="pq-tab">Education</span></div><span class="pq-account"></span>
  </div>
  <div class="pq-app-layout">
   <aside class="pq-mini-side"><div class="pq-mini-new">＋ New strategy</div><div class="pq-side-label">Recent projects</div><div class="pq-project active">BTC momentum study</div><div class="pq-project">Gold trend structure</div><div class="pq-project">Adaptive volatility</div><div class="pq-side-label">Workspace</div><div class="pq-project">Saved DSL projects</div><div class="pq-project">Research questions</div></aside>
   <main class="pq-mini-main">
    <div class="pq-mini-heading"><div><h3>Natural Language Strategy Chat</h3><p>Describe, compile and inspect one reproducible historical simulation.</p></div><span class="pq-status">Simulation complete</span></div>
    <div class="pq-preview-grid">
     <div class="pq-mini-card">
      <div class="pq-mini-cardhead"><span>Equity curve</span><span>BTC-USD · 1h</span></div>
      <div class="pq-chart"><svg viewBox="0 0 760 270" preserveAspectRatio="none" role="img" aria-label="Illustrative equity curve"><defs><linearGradient id="pqArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#6071ef" stop-opacity=".20"/><stop offset="100%" stop-color="#6071ef" stop-opacity="0"/></linearGradient><linearGradient id="pqLine" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#4b5eea"/><stop offset="56%" stop-color="#8d61e2"/><stop offset="100%" stop-color="#25b8c5"/></linearGradient></defs><g stroke="#ececef" stroke-width="1"><line x1="0" y1="35" x2="760" y2="35"/><line x1="0" y1="95" x2="760" y2="95"/><line x1="0" y1="155" x2="760" y2="155"/><line x1="0" y1="215" x2="760" y2="215"/><line x1="120" y1="0" x2="120" y2="250"/><line x1="280" y1="0" x2="280" y2="250"/><line x1="440" y1="0" x2="440" y2="250"/><line x1="600" y1="0" x2="600" y2="250"/></g><path d="M0 220C28 214 45 225 72 205s40-6 67-22 48 2 76-25 40-7 67-17 46 10 73-22 47-9 74-27 46 1 72-19 47 5 76-16 47-5 73-21 56-4 110-17V270H0Z" fill="url(#pqArea)"/><path d="M0 220C28 214 45 225 72 205s40-6 67-22 48 2 76-25 40-7 67-17 46 10 73-22 47-9 74-27 46 1 72-19 47 5 76-16 47-5 73-21 56-4 110-17" fill="none" stroke="url(#pqLine)" stroke-width="3" stroke-linecap="round"/></svg></div>
      <div class="pq-metrics"><div class="pq-metric"><span>Return</span><strong>+8.42%</strong></div><div class="pq-metric"><span>Drawdown</span><strong>−3.10%</strong></div><div class="pq-metric"><span>Trades</span><strong>18</strong></div></div>
     </div>
     <div class="pq-mini-card"><div class="pq-mini-cardhead"><span>Strategy conversation</span><span>Audit ready</span></div><div class="pq-chat"><div class="pq-message user">Test a BTC-USD momentum strategy on 1-hour candles with a deterministic risk limit.</div><div class="pq-message">The request was compiled into PocketQuant DSL and simulated on historical candles.</div><div class="pq-code">strategy_id: btc_momentum<br>direction: long<br>entry: ema_9 crosses ema_21<br>risk: stop_loss_pct = 3</div><div class="pq-mini-disclaimer">Historical simulation only. Illustrative interface values do not predict future results.</div></div></div>
    </div>
   </main>
  </div>
 </div>
</section>
"""


def render_login_landing(
    auth_component: Callable[..., Any],
    *,
    firebase_config: dict[str, str],
    logout_nonce: str,
    legal_urls: dict[str, str],
) -> dict | None:
    """Restore Firebase before making the public login interface visible.

    Streamlit session state is process-local. If an instance is replaced, the
    browser can reconnect without ``auth_uid`` even though Firebase still has a
    valid local session. A hidden bootstrap component resolves that client state
    before the landing page is eligible to render.
    """

    auth_render = int(st.session_state.get("_auth_controls_render", 0) or 0)
    bootstrap_result = auth_component(
        firebaseConfig=firebase_config,
        logoutNonce=logout_nonce,
        showControls=False,
        key=f"firebase_auth_bootstrap_{auth_render}",
        default=None,
    )
    bootstrap_event = (
        str(bootstrap_result.get("event", ""))
        if isinstance(bootstrap_result, dict)
        else ""
    )
    if bootstrap_event == "authenticated":
        return bootstrap_result
    if bootstrap_event != "signed_out":
        st.markdown(
            """
            <style>
            .pq-auth-restoring {
                min-height: 68vh; display: grid; place-items: center;
                color: #696c74; text-align: center;
            }
            .pq-auth-restoring span {
                display: inline-block; width: 8px; height: 8px;
                margin-right: 8px; border-radius: 50%; background: #6071ef;
                animation: pqAuthPulse 1.1s ease-in-out infinite;
            }
            @keyframes pqAuthPulse { 50% { opacity: .28; transform: scale(.72); } }
            </style>
            <div class="pq-auth-restoring"><div><span></span>Restoring your session…</div></div>
            """,
            unsafe_allow_html=True,
        )
        return bootstrap_result if isinstance(bootstrap_result, dict) else None

    st.markdown(LANDING_CSS, unsafe_allow_html=True)
    st.markdown(
        f'<nav class="pq-land-nav"><div class="pq-land-brand"><span class="pq-land-mark"></span>PocketQuant</div><div class="pq-land-links"><a href="#pq-platform-preview">Platform</a><a href="{legal_urls["terms"]}">Terms</a><a href="{legal_urls["privacy"]}">Privacy</a></div></nav>',
        unsafe_allow_html=True,
    )
    hero, auth = st.columns([1.55, .85], gap="large", vertical_alignment="center")
    with hero:
        st.markdown(
            """<section class="pq-land-copy"><div class="pq-land-eyebrow"><span class="pq-land-dot"></span>Deterministic strategy research</div><h1>From market idea to <span class="pq-land-gradient">reproducible test.</span></h1><p>Describe a strategy in plain language, inspect the exact DSL and run it through a deterministic historical simulation engine. Research observations, build complex logic and keep every experiment auditable.</p><div class="pq-land-pills"><span class="pq-land-pill">Natural language</span><span class="pq-land-pill">Auditable DSL</span><span class="pq-land-pill">Historical research</span><span class="pq-land-pill">Cloud-saved projects</span></div></section>""",
            unsafe_allow_html=True,
        )
    with auth:
        with st.container(key="pq_landing_auth_card"):
            st.markdown(
                '<div class="pq-auth-kicker">Your research workspace</div><h2 class="pq-auth-title">Enter PocketQuant</h2><p class="pq-auth-copy">Sign in to continue to your strategy chats, DSL projects and historical research.</p>',
                unsafe_allow_html=True,
            )
            result = auth_component(
                firebaseConfig=firebase_config,
                logoutNonce=logout_nonce,
                showControls=True,
                key=f"firebase_auth_gate_{auth_render}",
                default=None,
            )
            st.markdown('<div class="pq-auth-note"><span class="pq-auth-lock"></span>Authentication is verified server-side.</div>', unsafe_allow_html=True)
            if st.button(
                "Reload sign-in controls",
                key="pq_reload_auth_controls",
                use_container_width=True,
                help="Use this if the sign-in controls did not load completely.",
            ):
                st.session_state._auth_controls_render = auth_render + 1
                st.rerun()

    auth_event = str(result.get("event", "")) if isinstance(result, dict) else ""
    if auth_event == "signed_out":
        st.markdown('<div id="pq-platform-preview"></div>', unsafe_allow_html=True)
        st.markdown(PREVIEW_HTML, unsafe_allow_html=True)
        st.markdown(
            """<section class="pq-value-strip"><div class="pq-value"><span class="pq-value-index">01</span><strong>Describe the idea</strong><p>Start in natural language without learning syntax before the first experiment.</p></div><div class="pq-value"><span class="pq-value-index">02</span><strong>Inspect the definition</strong><p>Every generated strategy remains visible as deterministic, copyable DSL.</p></div><div class="pq-value"><span class="pq-value-index">03</span><strong>Simulate historically</strong><p>The engine compiles conditions and replays them against historical data.</p></div><div class="pq-value"><span class="pq-value-index">04</span><strong>Research before coding</strong><p>Measure historical events and outcomes separately from trade simulation.</p></div></section>""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<footer class="pq-land-footer"><span>© 2026 PocketQuant · Historical simulation and research software</span><span class="pq-footer-links"><a href="{legal_urls["terms"]}">Nutzungsbedingungen</a><a href="{legal_urls["privacy"]}">Datenschutz</a><a href="{legal_urls["imprint"]}">Impressum</a></span></footer>',
            unsafe_allow_html=True,
        )
    elif auth_event != "authenticated":
        st.caption("Restoring your existing session…")
    return result if isinstance(result, dict) else None
