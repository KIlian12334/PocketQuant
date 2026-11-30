"""Public PocketQuant landing page and Firebase authentication gate."""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st

import waitlist_service


LANDING_CSS = r"""
<style>
:root{--ink:#111318;--muted:#626770;--line:#dfe2e7;--paper:#fbfcfd;--blue:#3157dc;--green:#087f5b;--amber:#d97706}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stSidebar"]{display:none!important}
.stApp{color:var(--ink);font-family:Inter,ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:var(--paper)}
[data-testid="stAppViewContainer"]>.main .block-container{width:min(100%,1220px);max-width:1220px;padding:1rem 2rem 3rem}
.pq-nav{display:flex;align-items:center;justify-content:space-between;min-height:54px;border-bottom:1px solid var(--line)}
.pq-brand{display:flex;align-items:center;gap:10px;font-size:17px;font-weight:800}.pq-mark{display:grid;place-items:center;width:29px;height:29px;border-radius:7px;background:#111318;color:#fff;font-size:13px}
.pq-navlinks{display:flex;align-items:center;gap:20px;font-size:12px}.pq-nav a,.pq-footer a{color:var(--muted);text-decoration:none}.pq-nav a:hover,.pq-footer a:hover{color:var(--ink)}
.pq-hero{padding:4.6rem 0 3.2rem;max-width:920px}.pq-kicker{display:flex;align-items:center;gap:8px;margin-bottom:18px;color:var(--blue);font-size:12px;font-weight:750;text-transform:uppercase}.pq-kicker:before{content:"";width:22px;height:2px;background:var(--blue)}
.pq-hero h1{margin:0;font-size:clamp(3.7rem,8vw,7.6rem);line-height:.9;font-weight:820;letter-spacing:0}.pq-promise{max-width:810px;margin:1.55rem 0 0;font-size:clamp(1.55rem,3vw,2.65rem);line-height:1.08;font-weight:690;letter-spacing:0}.pq-promise strong{color:var(--blue)}
.pq-sub{max-width:650px;margin:1rem 0 0;color:var(--muted);font-size:16px;line-height:1.55}.pq-risk{display:inline-flex;align-items:center;gap:8px;margin-top:1.25rem;padding:8px 0;color:#30343b;font-size:13px;font-weight:650}.pq-risk:before{content:"";width:8px;height:8px;border-radius:2px;background:var(--amber)}
.pq-flow{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid var(--line);border-bottom:1px solid var(--line)}.pq-step{min-height:130px;padding:22px 28px 22px 0}.pq-step+.pq-step{padding-left:28px;border-left:1px solid var(--line)}.pq-step span{color:var(--blue);font-size:11px;font-weight:800}.pq-step strong{display:block;margin-top:13px;font-size:19px}.pq-step p{margin:6px 0 0;color:var(--muted);font-size:13px;line-height:1.5}
.pq-choice-head{padding:4rem 0 1.4rem}.pq-choice-head h2{margin:0;font-size:clamp(2rem,4vw,3.4rem);letter-spacing:0}.pq-choice-head p{margin:.65rem 0 0;color:var(--muted);font-size:15px}
.pq-offer{height:100%;padding:24px 0;border-top:3px solid var(--ink)}.pq-offer.wait{border-color:var(--green)}.pq-offer-tag{color:var(--muted);font-size:11px;font-weight:800;text-transform:uppercase}.pq-offer h3{margin:12px 0 8px;font-size:25px}.pq-price{font-size:34px;font-weight:820}.pq-price small{color:var(--muted);font-size:13px;font-weight:600}.pq-offer p{min-height:48px;color:var(--muted);font-size:13px;line-height:1.55}.pq-benefits{display:grid;gap:9px;margin:18px 0}.pq-benefits span{font-size:13px}.pq-benefits span:before{content:"\2713";margin-right:9px;color:var(--green);font-weight:800}
.pq-login-shell{padding:1.25rem 0}.pq-login-shell h3{margin:0 0 5px;font-size:20px}.pq-login-shell p{margin:0 0 14px;color:var(--muted);font-size:12px;line-height:1.45}.pq-auth-note{margin-top:7px;color:#81868e;font-size:10px;text-align:center}
.st-key-pq_waitlist_form{padding:1.25rem 0}.st-key-pq_waitlist_form [data-testid="stForm"]{border:0!important;padding:0!important}.st-key-pq_waitlist_form label{font-size:12px!important}
.pq-shared{margin-top:1rem;padding:13px 15px;border-left:3px solid var(--green);background:#eff8f4;color:#245c4b;font-size:12px;line-height:1.45}
.pq-proof{margin-top:4rem;padding:2rem 0;border-top:1px solid var(--line)}.pq-proof h2{max-width:760px;margin:0;font-size:30px}.pq-terminal{margin-top:1.5rem;overflow:hidden;border:1px solid #20242b;border-radius:7px;background:#14171c;color:#dbe0e7;box-shadow:0 22px 55px rgba(25,30,38,.13)}.pq-terminal-top{display:flex;justify-content:space-between;padding:11px 15px;border-bottom:1px solid #2b3038;color:#929aa5;font-size:10px}.pq-terminal-body{display:grid;grid-template-columns:1fr 1fr;min-height:245px}.pq-query{padding:24px;border-right:1px solid #2b3038}.pq-query span,.pq-result span{color:#858e9a;font-size:10px;text-transform:uppercase}.pq-query p{margin:14px 0 0;font-size:17px;line-height:1.5}.pq-result{padding:24px}.pq-metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin-top:16px}.pq-metric{padding:12px;border:1px solid #303640}.pq-metric b{display:block;margin-top:5px;color:#fff;font-size:20px}.pq-metric small{color:#8f98a4;font-size:9px}.pq-fail{margin-top:14px;color:#ffbd66;font-size:12px}
.pq-footer{display:flex;justify-content:space-between;gap:18px;padding:2.5rem 0 .5rem;color:#8a8f97;font-size:10px}.pq-footer-links{display:flex;gap:16px}
@media(max-width:800px){[data-testid="stAppViewContainer"]>.main .block-container{padding:.8rem 1rem 2rem}.pq-navlinks a:first-child{display:none}.pq-hero{padding:3.1rem 0 2.5rem}.pq-hero h1{font-size:3rem;white-space:nowrap}.pq-flow{grid-template-columns:1fr}.pq-step{min-height:auto;padding:18px 0}.pq-step+.pq-step{padding:18px 0;border-left:0;border-top:1px solid var(--line)}.pq-terminal-body{grid-template-columns:1fr}.pq-query{border-right:0;border-bottom:1px solid #2b3038}.pq-choice-head{padding-top:3rem}.pq-footer{flex-direction:column}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{transition:none!important;animation:none!important}}
</style>
"""


PROOF_HTML = r"""
<section class="pq-proof" id="how-it-works">
 <h2>One idea. One historical reality check.</h2>
 <div class="pq-terminal" aria-label="Illustrative PocketQuant result">
  <div class="pq-terminal-top"><span>POCKETQUANT / NATURAL LANGUAGE</span><span>SIMULATION COMPLETE</span></div>
  <div class="pq-terminal-body">
   <div class="pq-query"><span>Your idea</span><p>Buy Bitcoin when the 20-day average crosses above the 50-day average. Exit on the reverse cross. Risk 2%.</p></div>
   <div class="pq-result"><span>What the test found</span><div class="pq-metrics"><div class="pq-metric"><small>RETURN</small><b>+8.4%</b></div><div class="pq-metric"><small>MAX DRAWDOWN</small><b>-6.1%</b></div><div class="pq-metric"><small>TRADES</small><b>18</b></div><div class="pq-metric"><small>WIN RATE</small><b>44%</b></div></div><div class="pq-fail">Weak spot: most losses clustered in sideways markets.</div></div>
  </div>
 </div>
</section>
"""


def _render_waitlist_form() -> None:
    with st.container(key="pq_waitlist_form"):
        with st.form("public_waitlist", clear_on_submit=True):
            email = st.text_input(
                "Email address",
                placeholder="you@example.com",
                autocomplete="email",
            )
            consent = st.checkbox(
                "Email me when the more stable release is ready and about my founding discount."
            )
            submitted = st.form_submit_button(
                "Join the waitlist",
                type="primary",
                use_container_width=True,
            )
        if submitted:
            try:
                result = waitlist_service.join_waitlist(
                    email,
                    marketing_consent=consent,
                )
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                st.error("The waitlist is temporarily unavailable. Please try again.")
            else:
                if result["already_joined"]:
                    st.success("You are already on the list. Your discount is reserved.")
                else:
                    st.success("You are on the list. We will email you when the stable release is ready.")


def render_login_landing(
    auth_component: Callable[..., Any],
    *,
    firebase_config: dict[str, str],
    logout_nonce: str,
    legal_urls: dict[str, str],
) -> dict | None:
    """Render the public offer after Firebase session restoration completes."""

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
    bootstrap_failed = bootstrap_event == "auth_error"
    if bootstrap_event not in {"signed_out", "auth_error"}:
        st.markdown(
            '<div style="min-height:68vh;display:grid;place-items:center;color:#626770">Restoring your session...</div>',
            unsafe_allow_html=True,
        )
        return bootstrap_result if isinstance(bootstrap_result, dict) else None

    st.markdown(LANDING_CSS, unsafe_allow_html=True)
    st.markdown(
        f'<nav class="pq-nav"><div class="pq-brand"><span class="pq-mark">PQ</span>PocketQuant</div><div class="pq-navlinks"><a href="#how-it-works">How it works</a><a href="{legal_urls["terms"]}">Terms</a><a href="{legal_urls["privacy"]}">Privacy</a></div></nav>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """<section class="pq-hero"><div class="pq-kicker">Strategy simulation in seconds</div><h1>PocketQuant</h1><div class="pq-promise">If you can describe your idea, <strong>we can simulate it.</strong> In seconds.</div><p class="pq-sub">See what your strategy would have done, where it lost money, and whether the idea survives contact with historical data.</p><div class="pq-risk">Paid beta: potentially way cheaper than trading an untested strategy.</div></section>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<section class="pq-flow"><div class="pq-step"><span>01</span><strong>Describe it.</strong><p>Write the strategy the way you would explain it to another person.</p></div><div class="pq-step"><span>02</span><strong>Wait about 20 seconds.</strong><p>PocketQuant turns the idea into rules and runs the historical simulation.</p></div><div class="pq-step"><span>03</span><strong>See what happened.</strong><p>Inspect every trade, the drawdown, and exactly where the strategy failed.</p></div></section>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<section class="pq-choice-head"><h2>Start now, or wait for fewer rough edges.</h2><p>Both options reserve the same exclusive founding lifetime discount.</p></section>',
        unsafe_allow_html=True,
    )

    paid, waiting = st.columns(2, gap="large")
    with paid:
        st.markdown(
            """<section class="pq-offer"><div class="pq-offer-tag">Paid beta / available now</div><h3>Test ideas today</h3><div class="pq-price">EUR 6.99 <small>/ month</small></div><p>Use the full research workspace while the product is still improving.</p><div class="pq-benefits"><span>Unlimited idea simulations</span><span>Full strategy and research workspace</span><span>Founding price for your uninterrupted subscription</span><span>Cancel monthly</span></div></section><div class="pq-login-shell"><h3>Sign in or create your account</h3><p>Checkout appears inside your account after sign-in.</p></div>""",
            unsafe_allow_html=True,
        )
        result = auth_component(
            firebaseConfig=firebase_config,
            logoutNonce=logout_nonce,
            showControls=True,
            key=f"firebase_auth_gate_{auth_render}",
            default=None,
        )
        st.markdown(
            '<div class="pq-auth-note">Secure sign-in. Payment is handled by Stripe.</div>',
            unsafe_allow_html=True,
        )
        if st.button(
            "Reload sign-in controls",
            key="pq_reload_auth_controls",
            use_container_width=True,
            help="Reload the account controls if they did not appear.",
        ):
            st.session_state._auth_controls_render = auth_render + 1
            st.rerun()

    with waiting:
        st.markdown(
            """<section class="pq-offer wait"><div class="pq-offer-tag">Waitlist / no payment</div><h3>Wait for the stable release</h3><div class="pq-price">Free <small>to join</small></div><p>Get one email when more features are live and the most likely beta bugs are fixed.</p><div class="pq-benefits"><span>No charge today</span><span>Release reminder by email</span><span>Same founding lifetime discount reserved</span><span>No account required yet</span></div></section>""",
            unsafe_allow_html=True,
        )
        _render_waitlist_form()
        st.markdown(
            '<div class="pq-shared"><strong>Same founding offer.</strong> Paid beta users get it now. Waitlist members can claim it when the more stable release opens.</div>',
            unsafe_allow_html=True,
        )

    auth_event = str(result.get("event", "")) if isinstance(result, dict) else ""
    if auth_event == "signed_out":
        st.markdown(PROOF_HTML, unsafe_allow_html=True)
        st.markdown(
            f'<footer class="pq-footer"><span>2026 PocketQuant / Historical simulation software, not investment advice.</span><span class="pq-footer-links"><a href="{legal_urls["terms"]}">Terms</a><a href="{legal_urls["privacy"]}">Privacy</a><a href="{legal_urls["imprint"]}">Imprint</a></span></footer>',
            unsafe_allow_html=True,
        )
    elif bootstrap_failed:
        st.caption("Session restore timed out. Sign in below to continue.")
    elif auth_event != "authenticated":
        st.caption("Restoring your existing session...")
    return result if isinstance(result, dict) else None
