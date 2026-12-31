import logging
from datetime import datetime
import streamlit as st

from configs.settings import (
    OWNER_CATEGORY_MAP,
    VALID_BODY_TYPES,
    VALID_BRANDS,
    VALID_CITIES,
    VALID_FUEL_TYPES,
    VALID_MODELS,
    VALID_STATES,
    VALID_TRANSMISSIONS,
)
from src.agent.chatbot import chat_with_advisor
from src.agent.tools.car_tools import (
    calculate_emi_details,
    calculate_fuel_cost,
    compare_cars,
    predict_car_price,
)
from src.agent.workflow import car_advisor_agent

logger = logging.getLogger(__name__)


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AutoAdvisor AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# DESIGN SYSTEM (single source of all CSS)
# ==========================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* 1. Tokens */
:root {
    color-scheme: light;
    --aa-blue: #0042AA;
    --aa-cyan: #00AAE4;
    --aa-cyan-soft: #E8F9FE;
    --aa-blue-soft: #EAF1FC;
    --aa-hover: #D9F2FC;
    --aa-white: #FFFFFF;
    --aa-black: #000000;
    --aa-border: #BFD9EA;
    --aa-shadow: 0 6px 20px rgba(0, 66, 170, 0.07);
    --aa-font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* 2. Black text everywhere, including portals (menus, tooltips) */
body, body * {
    color: var(--aa-black) !important;
    -webkit-text-fill-color: var(--aa-black) !important;
}
input::placeholder, textarea::placeholder { opacity: 1 !important; }

/* 3. Page shell and typography */
html, body { background: var(--aa-white) !important; }
.stApp {
    background: linear-gradient(160deg, #FFFFFF 0%, #F7FCFF 60%, var(--aa-cyan-soft) 100%) !important;
    font-family: var(--aa-font);
}
.stApp :is(h1, h2, h3, h4, h5, p, li, label, input, textarea, button, table) { font-family: var(--aa-font); }
.stApp :is(h1, h2, h3, h4, h5) { letter-spacing: -0.015em; }
.stApp p, .stApp li { line-height: 1.6; }
.stApp code { background: var(--aa-blue-soft) !important; border-radius: 5px; padding: 1px 6px; }
.stApp pre { background: var(--aa-white) !important; border: 1px solid var(--aa-border); border-radius: 10px; }
hr { border-color: var(--aa-border) !important; }

/* The header stays visible so the collapsed sidebar can be reopened */
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"] { display: none !important; }

.block-container { max-width: 1280px !important; padding: 3rem 2rem !important; }

/* 4. Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F0FAFE 100%) !important;
    border-right: 1px solid var(--aa-border);
    box-shadow: 4px 0 18px rgba(0, 66, 170, 0.05);
}
.sidebar-brand { display: flex; align-items: center; gap: 12px; padding: 4px 0; }
.sidebar-logo {
    width: 40px; height: 40px; flex: none; border-radius: 12px;
    background: var(--aa-cyan-soft); border: 2px solid var(--aa-blue);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 15px;
}
.stApp .sidebar-title { font-size: 17px; font-weight: 800; margin: 0; line-height: 1.3; }
.stApp .sidebar-sub { font-size: 12px; margin: 0; }
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: 6px; }
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
    width: 100%; margin: 0; padding: 9px 12px;
    background: var(--aa-white); border: 1px solid var(--aa-border); border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover { background: var(--aa-cyan-soft); }
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: var(--aa-blue-soft); border-color: var(--aa-blue); box-shadow: inset 4px 0 0 var(--aa-blue);
}

/* 5. Headers and cards */
.page-header {
    background: linear-gradient(110deg, var(--aa-cyan-soft) 0%, #FFFFFF 75%);
    border: 1px solid var(--aa-border); border-left: 6px solid var(--aa-blue); border-radius: 16px;
    padding: 24px 28px; margin-bottom: 20px; box-shadow: var(--aa-shadow);
}
.stApp .page-title { font-size: 28px; font-weight: 800; margin: 0 0 4px; padding: 0; }
.stApp .page-subtitle { font-size: 14px; margin: 0; }
.stApp .section-heading { font-size: 18px; font-weight: 800; margin: 18px 0 10px; }

.saas-card, .kpi-card, .qa-card, [data-testid="stMetric"], [data-testid="stForm"] {
    background: var(--aa-white) !important;
    border: 1px solid var(--aa-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--aa-shadow);
}
.saas-card, .kpi-card, .qa-card { border-top: 3px solid var(--aa-cyan) !important; }
.saas-card, .kpi-card { padding: 18px 20px; margin-bottom: 14px; }
.kpi-card { min-height: 112px; }
.qa-card { padding: 20px; min-height: 165px; margin-bottom: 10px; }
[data-testid="stForm"] { padding: 24px !important; }
[data-testid="stMetric"] { padding: 14px 16px; }
.qa-icon { font-size: 22px; margin-bottom: 8px; }
.stApp .qa-title { font-size: 16px; font-weight: 800; margin: 0 0 6px; }
.stApp .qa-desc { font-size: 13px; margin: 0; }
.kpi-label { font-size: 13px; font-weight: 600; }
.stApp .kpi-value { font-size: 24px; font-weight: 800; margin: 2px 0 0; }
.kpi-sub { font-size: 12px; font-weight: 500; margin-top: 4px; }
[data-testid="stMetricValue"] { font-size: 1.55rem !important; font-weight: 800; }

.activity-card { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
.activity-type { font-size: 12px; font-weight: 600; }
.activity-main { font-size: 16px; font-weight: 700; margin-top: 3px; }
.activity-side { text-align: right; }
.stApp .empty-title { font-weight: 700; margin: 0 0 4px; }
.stApp .empty-text { font-size: 13px; margin: 0; }

/* 6. Buttons: light surfaces so black labels stay readable */
.stButton button, .stFormSubmitButton button {
    width: 100%; min-height: 44px; padding: 9px 16px;
    background: linear-gradient(110deg, #DCEBFF 0%, #D5F5FF 100%) !important;
    border: 1.5px solid var(--aa-blue) !important;
    border-radius: 10px !important;
    transition: box-shadow .15s ease, border-color .15s ease;
}
.stButton button p, .stFormSubmitButton button p { font-size: 14px; font-weight: 700; }
.stButton button:hover, .stFormSubmitButton button:hover {
    background: var(--aa-hover) !important;
    border-color: var(--aa-cyan) !important;
    box-shadow: 0 6px 16px rgba(0, 66, 170, .15);
}
button:focus-visible { outline: 3px solid var(--aa-cyan) !important; outline-offset: 2px; }

/* 7. Widget labels */
[data-testid="stWidgetLabel"] p { font-size: 13px; font-weight: 600; }

/* 8. Text, number and chat fields */
[data-testid="stTextInputRootElement"],
[data-testid="stNumberInputContainer"],
[data-testid="stTextAreaRootElement"] {
    background: var(--aa-white) !important;
    border: 1px solid var(--aa-border) !important;
    border-radius: 10px !important;
    overflow: hidden;
}
[data-testid="stTextInputRootElement"] *,
[data-testid="stNumberInputContainer"] div,
[data-testid="stTextAreaRootElement"] *,
.stApp input:not([type="radio"]):not([type="checkbox"]),
.stApp textarea {
    background-color: var(--aa-white) !important;
    caret-color: var(--aa-black);
}
[data-testid="stNumberInputContainer"] button {
    background: var(--aa-cyan-soft) !important;
    border: 0 !important;
    border-left: 1px solid var(--aa-border) !important;
}
[data-testid="stNumberInputContainer"] button:hover:not(:disabled) { background: var(--aa-hover) !important; }
[data-testid="stNumberInputContainer"] button svg { fill: var(--aa-blue) !important; color: var(--aa-blue) !important; }

/* 9. Selectbox (BaseWeb in older Streamlit, React Aria in 1.59+) */
:is([data-testid="stSelectbox"], [data-testid="stMultiSelect"]) :is(div, input, button, span, svg) {
    background-color: var(--aa-white) !important;
    background-image: none !important;
    border-color: transparent !important;
    box-shadow: none !important;
}
:is([data-testid="stSelectbox"], [data-testid="stMultiSelect"]) [data-testid="stWidgetLabel"] + * {
    background: var(--aa-white) !important;
    border: 1px solid var(--aa-border) !important;
    border-radius: 10px !important;
    overflow: hidden;
}
:is([data-testid="stSelectbox"], [data-testid="stMultiSelect"]) svg { fill: var(--aa-blue) !important; color: var(--aa-blue) !important; }

:is([data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], [data-testid="stTextAreaRootElement"]):focus-within,
:is([data-testid="stSelectbox"], [data-testid="stMultiSelect"]) [data-testid="stWidgetLabel"] + *:focus-within {
    border-color: var(--aa-blue) !important;
    box-shadow: 0 0 0 3px rgba(0, 170, 228, .2) !important;
}

/* 10. Dropdown menus, popovers and tooltips */
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stMultiSelectDropdown"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"],
[data-baseweb="tooltip"] > div,
[role="tooltip"] {
    background-color: var(--aa-white) !important;
}
[data-testid="stSelectboxVirtualDropdown"] { border: 1px solid var(--aa-border) !important; border-radius: 10px; }
:is([data-testid="stSelectboxVirtualDropdown"], [role="listbox"], [role="tooltip"], [data-baseweb="tooltip"]) div:not([role="option"]) {
    background-color: transparent !important;
}
[role="option"] { background-color: var(--aa-white) !important; cursor: pointer; }
[role="option"] * { background-color: transparent !important; }
[role="option"][aria-selected="true"] { background-color: var(--aa-blue-soft) !important; font-weight: 700; }
[role="option"]:is(:hover, [data-hovered], [data-focused]) { background-color: var(--aa-hover) !important; }

/* 11. Tabs, expanders, tables, JSON, alerts */
.stTabs [role="tablist"] {
    gap: 4px; padding: 4px;
    background: var(--aa-cyan-soft); border: 1px solid var(--aa-border); border-radius: 12px;
}
.stTabs [role="tab"] { padding: 0 16px; border-radius: 9px; }
.stTabs [role="tab"][aria-selected="true"] { background: var(--aa-white); box-shadow: inset 0 -3px 0 var(--aa-blue); }

[data-testid="stExpander"] details {
    background: var(--aa-white) !important; border: 1px solid var(--aa-border) !important; border-radius: 14px !important;
}
[data-testid="stExpander"] summary { background: var(--aa-white) !important; }
[data-testid="stExpander"] summary:hover { background: var(--aa-cyan-soft) !important; }
[data-testid="stExpander"] summary svg { fill: var(--aa-blue) !important; color: var(--aa-blue) !important; }

[data-testid="stTable"] table { width: 100%; border-collapse: collapse; background: var(--aa-white) !important; }
[data-testid="stTable"] :is(th, td) {
    padding: 9px 14px; background: var(--aa-white) !important; border-color: var(--aa-border) !important;
}
[data-testid="stTable"] thead th { background: var(--aa-blue-soft) !important; font-weight: 700; }

[data-testid="stJson"], [data-testid="stJson"] * { background-color: var(--aa-white) !important; }
[data-testid="stAlert"] > div, [data-testid="stAlertContainer"] {
    background: var(--aa-cyan-soft) !important; border: 1px solid var(--aa-border); border-left: 4px solid var(--aa-blue);
}

/* 12. Chat */
[data-testid="stChatMessage"] {
    background: var(--aa-white) !important; border: 1px solid var(--aa-border); border-radius: 14px;
}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
    background: var(--aa-cyan-soft) !important;
}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div {
    background: var(--aa-white) !important; border-radius: 12px !important;
}
[data-testid="stChatInput"] { border: 1.5px solid var(--aa-blue); }
[data-testid="stChatInput"] div { background-color: var(--aa-white) !important; }
[data-testid="stChatInput"] button { background: var(--aa-cyan-soft) !important; }
[data-testid="stChatInput"] button svg { fill: var(--aa-blue) !important; color: var(--aa-blue) !important; }

.ai-hero-wrap { text-align: center; max-width: 760px; margin: 0 auto; padding: 2.5rem 1rem 1.5rem; }
.stApp .ai-hero-title { font-size: clamp(32px, 4vw, 46px); font-weight: 800; }
.stApp .ai-hero-sub { font-size: 16px; }

/* 13. Result badges */
.status-badge-good, .status-badge-fair, .status-badge-over {
    display: inline-block; padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 700;
}
.status-badge-good { background: #DDF7E8; border: 1px solid #4DB980; }
.status-badge-fair { background: var(--aa-blue-soft); border: 1px solid #7FA6E0; }
.status-badge-over { background: #FFF1D6; border: 1px solid #D9A93F; }

/* 14. Footer (direct-child match, so it does not style the whole page) */
[data-testid="stVerticalBlock"]:has(> :is([data-testid="stElementContainer"], .element-container) #global-footer-anchor) {
    background: linear-gradient(115deg, #FFFFFF 0%, var(--aa-cyan-soft) 100%);
    border: 1px solid var(--aa-border); border-top: 4px solid var(--aa-blue); border-radius: 16px;
    padding: 26px 28px 18px; margin-top: 36px; box-shadow: var(--aa-shadow);
}
.footer-brand { font-size: 22px; font-weight: 800; }
.footer-subtitle, .footer-nav-label { font-size: 13px; font-weight: 700; }
.stApp .footer-description, .stApp .footer-disclaimer { font-size: 13px; }
.footer-rule { border-top: 1px solid var(--aa-border); margin-top: 14px; padding-top: 12px; }
.footer-meta { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
.footer-bottom { font-size: 12px; font-weight: 600; }

/* 15. Small screens */
@media (max-width: 768px) {
    .block-container { padding: 3rem 1rem 2rem !important; }
    .page-header { padding: 18px; }
    .stApp .page-title { font-size: 23px; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# HELPERS & SESSION STATE
# ==========================================

NAV_ITEMS = [
    "Dashboard",
    "AI Car Assistant",
    "Manual Price Prediction",
    "Deal Analyzer",
    "Car Comparison",
    "Financial Calculator",
]

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Dashboard"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "manual_pred_result" not in st.session_state:
    st.session_state.manual_pred_result = None

if "deal_result_state" not in st.session_state:
    st.session_state.deal_result_state = None

if "compare_result_state" not in st.session_state:
    st.session_state.compare_result_state = None

if "emi_calc_result" not in st.session_state:
    st.session_state.emi_calc_result = None

if "fuel_calc_result" not in st.session_state:
    st.session_state.fuel_calc_result = None


def _render_tool_calls(tool_calls: list[dict], *, expanded: bool = False) -> None:
    """Render verified tool results safely as JSON objects or error alerts."""
    if not tool_calls:
        return
    with st.expander("Verified Tool Results", expanded=expanded):
        for tc in tool_calls:
            st.markdown(f"**Tool:** `{tc.get('tool', 'unknown')}`")
            result = tc.get("result")
            if isinstance(result, dict) and "error" in result:
                st.error(f"Tool error: {result['error']}")
            elif isinstance(result, (dict, list)):
                st.json(result)
            else:
                st.json({"value": result})


def _deal_badge_html(status: str) -> str:
    if status == "GOOD DEAL":
        return '<span class="status-badge-good">GOOD DEAL</span>'
    if status == "FAIR DEAL":
        return '<span class="status-badge-fair">FAIR DEAL</span>'
    return '<span class="status-badge-over">OVERPRICED</span>'


def _navigate_to(target: str) -> None:
    st.session_state.nav_page = target


def _render_back_to_dashboard(current_page: str) -> None:
    """Render a consistent Back to Dashboard button on all internal pages."""
    if current_page == "Dashboard":
        return
    left_col, _ = st.columns([1.5, 4.5])
    with left_col:
        st.markdown('<div id="back-dashboard-anchor"></div>', unsafe_allow_html=True)
        st.button(
            "← Back to Dashboard",
            key=f"back_dash_{current_page.lower().replace(' ', '_')}",
            on_click=_navigate_to,
            args=("Dashboard",),
        )


def _render_global_footer() -> None:
    """Render the footer with working navigation."""
    with st.container():
        st.markdown('<div id="global-footer-anchor"></div>', unsafe_allow_html=True)
        col_brand, col_nav = st.columns([1.6, 1.4], vertical_alignment="center")
        with col_brand:
            st.markdown(
                """
                <div class="footer-brand">AutoAdvisor AI</div>
                <div class="footer-subtitle">Intelligent Used-Car Deal Advisor</div>
                <p class="footer-description">
                    Make smarter used-car decisions with AI-powered price estimation,
                    deal analysis and financial insights.
                </p>
                """,
                unsafe_allow_html=True,
            )
        with col_nav:
            st.markdown('<div class="footer-nav-label">Explore AutoAdvisor</div>', unsafe_allow_html=True)
            n1, n2 = st.columns(2)
            with n1:
                st.button("Dashboard", key="footer_nav_dashboard", on_click=_navigate_to,
                          args=("Dashboard",), use_container_width=True)
                st.button("Price Prediction", key="footer_nav_pred", on_click=_navigate_to,
                          args=("Manual Price Prediction",), use_container_width=True)
            with n2:
                st.button("AI Assistant", key="footer_nav_chat", on_click=_navigate_to,
                          args=("AI Car Assistant",), use_container_width=True)
                st.button("Deal Analyzer", key="footer_nav_deal", on_click=_navigate_to,
                          args=("Deal Analyzer",), use_container_width=True)

        st.markdown(
            """
            <div class="footer-rule">
                <p class="footer-disclaimer">
                    <strong>Prototype note:</strong>
                    Predictions and comparisons are experimental estimates based on a synthetic
                    training dataset. They are not verified real-world market prices or live car listings.
                </p>
                <div class="footer-rule footer-meta">
                    <span class="footer-bottom">© 2026 AutoAdvisor AI</span>
                    <span class="footer-bottom">Python · Gemini AI · XGBoost · LangGraph</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">AA</div>
            <div>
                <p class="sidebar-title">AutoAdvisor AI</p>
                <p class="sidebar-sub">Used-Car Intelligence · India</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    st.sidebar.radio(
        "Navigation",
        NAV_ITEMS,
        key="nav_page",
    )

    st.divider()
    st.caption(f"Active View: **{st.session_state.nav_page}**")
    st.caption("Model: XGBoost · Agent: Gemini + LangGraph")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()


page = st.session_state.nav_page
_render_back_to_dashboard(page)


# ==========================================
# 1. DASHBOARD
# ==========================================

if page == "Dashboard":
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">AutoAdvisor AI Dashboard</h1>
            <p class="page-subtitle">
                Your intelligent companion for used-car price estimates, deal checks, model comparisons,
                and loan &amp; fuel planning in India.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # User-friendly KPI & Summary Cards (no MAE, RMSE, or R² technical metrics)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Training Records</div>
                <p class="kpi-value">6,500</p>
                <div class="kpi-sub">Synthetic Indian Dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Active ML Model</div>
                <p class="kpi-value">XGBoost</p>
                <div class="kpi-sub">Price Valuation Engine</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Market Focus</div>
                <p class="kpi-value">India (INR ₹)</p>
                <div class="kpi-sub">10 Brands · 39 Models</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Advisor Tools</div>
                <p class="kpi-value">5 Built-In</p>
                <div class="kpi-sub">Price · Deal · EMI · Fuel · Compare</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Quick Actions
    st.markdown('<div class="section-heading">Quick Actions</div>', unsafe_allow_html=True)
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        st.markdown(
            """
            <div class="qa-card">
                <div class="qa-icon">💬</div>
                <p class="qa-title">AI Car Assistant</p>
                <p class="qa-desc">Ask questions about used cars and get AI-powered guidance.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open AI Assistant",
            key="qa_chat",
            on_click=_navigate_to,
            args=("AI Car Assistant",),
            use_container_width=True,
        )

    with qa2:
        st.markdown(
            """
            <div class="qa-card">
                <div class="qa-icon">🚗</div>
                <p class="qa-title">Manual Price Prediction</p>
                <p class="qa-desc">Enter car details manually and predict the estimated price.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Predict Car Price",
            key="qa_pred",
            on_click=_navigate_to,
            args=("Manual Price Prediction",),
            use_container_width=True,
        )

    with qa3:
        st.markdown(
            """
            <div class="qa-card">
                <div class="qa-icon">📊</div>
                <p class="qa-title">Deal Analyzer</p>
                <p class="qa-desc">Evaluate listed prices and calculate EMI.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Analyze a Deal",
            key="qa_deal",
            on_click=_navigate_to,
            args=("Deal Analyzer",),
            use_container_width=True,
        )

    with qa4:
        st.markdown(
            """
            <div class="qa-card">
                <div class="qa-icon">🧮</div>
                <p class="qa-title">Financial Calculator</p>
                <p class="qa-desc">Calculate EMI and estimated monthly fuel costs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open Calculator",
            key="qa_calc",
            on_click=_navigate_to,
            args=("Financial Calculator",),
            use_container_width=True,
        )

    # Recent Session Activity — buyer-friendly cards, no technical data table
    st.markdown('<div class="section-heading">Recent Session Activity</div>', unsafe_allow_html=True)
    if st.session_state.analysis_history:
        for item in reversed(st.session_state.analysis_history[-4:]):
            st.markdown(
                f"""
                <div class="saas-card activity-card">
                    <div>
                        <div class="activity-type">{item.get('Type','Car Analysis')}</div>
                        <div class="activity-main">{item.get('Vehicle','Vehicle')}</div>
                    </div>
                    <div class="activity-side">
                        <div class="activity-main">{item.get('Predicted (₹)','—')}</div>
                        <div class="activity-type">{item.get('Status','Completed')}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
            <div class="saas-card">
                <p class="empty-title">No analyses run in this session yet</p>
                <p class="empty-text">
                    Use Manual Price Prediction or Deal Analyzer above to see your recent estimates here.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==========================================
# 2. AI CAR ASSISTANT (GOOGLE AI MODE STYLE)
# ==========================================

elif page == "AI Car Assistant":
    if st.session_state.messages:
        _, top_r = st.columns([4.8, 1.2])
        with top_r:
            if st.button("Clear Chat", key="chat_page_clear", use_container_width=True):
                st.session_state.messages = []
                st.session_state.chat_history = []
                st.rerun()

    user_input = None

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="ai-hero-wrap">
                <h1 class="ai-hero-title">Meet AutoAdvisor AI</h1>
                <p class="ai-hero-sub">
                    Ask anything about used cars and make smarter buying decisions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        _, center_col, _ = st.columns([1, 4, 1])
        with center_col:
            with st.form("ai_landing_form", clear_on_submit=True):
                in_col, btn_col = st.columns([6, 1])
                with in_col:
                    landing_text = st.text_input(
                        "Ask AutoAdvisor AI",
                        placeholder="Ask about used-car prices, deals, EMI, fuel cost, or comparisons...",
                        label_visibility="collapsed",
                        key="ai_landing_input",
                    )
                with btn_col:
                    send_clicked = st.form_submit_button("➜", use_container_width=True)

            if send_clicked and landing_text and landing_text.strip():
                user_input = landing_text.strip()

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            s_col1, s_col2 = st.columns(2)
            suggestions = [
                "Find a suitable used car under ₹5 lakh.",
                "Compare Hyundai Creta and Kia Seltos.",
                "Calculate EMI for my car loan.",
                "Estimate monthly fuel cost for 1,000 km.",
            ]
            for idx, prompt in enumerate(suggestions):
                target_col = s_col1 if idx % 2 == 0 else s_col2
                with target_col:
                    if st.button(prompt, key=f"ai_suggest_{idx}", use_container_width=True):
                        st.session_state.pending_question = prompt
                        st.rerun()
    else:
        for message in st.session_state.messages:
            role = message["role"]
            avatar = "🧑" if role == "user" else "🤖"
            with st.chat_message(role, avatar=avatar):
                st.markdown(message["content"])
                _render_tool_calls(message.get("tool_calls", []), expanded=False)

        bottom_input = st.chat_input(
            "Ask a follow-up question about prices, deals, EMI, fuel cost, or comparisons..."
        )
        if bottom_input:
            user_input = bottom_input

    if "pending_question" in st.session_state:
        user_input = st.session_state.pop("pending_question")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("AutoAdvisor AI is thinking and checking tools..."):
                try:
                    advisor_out = chat_with_advisor(
                        user_input,
                        history=st.session_state.chat_history,
                    )
                    response = advisor_out["response"]
                    tool_calls = advisor_out.get("tool_calls", [])
                    intent = advisor_out.get("intent", "general_question")

                    st.caption(f"Intent: `{intent}` · Tools executed: `{len(tool_calls)}`")
                    if any(tc.get("is_error") for tc in tool_calls):
                        st.warning(
                            "One or more tool calls returned an error. "
                            "Review the Verified Tool Results below."
                        )

                    st.markdown(response)
                    _render_tool_calls(tool_calls, expanded=True)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response,
                            "tool_calls": tool_calls,
                        }
                    )
                    st.session_state.chat_history.extend(
                        [
                            {"role": "user", "parts": [{"text": user_input}]},
                            {"role": "model", "parts": [{"text": response}]},
                        ]
                    )
                    st.rerun()
                except Exception:
                    logger.exception("AI Assistant error")
                    st.error(
                        "Unable to generate a response right now. "
                        "Please verify your GEMINI_API_KEY and try again."
                    )


# ==========================================
# 3. MANUAL PRICE PREDICTION
# ==========================================

elif page == "Manual Price Prediction":
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Manual Car Price Prediction</h1>
            <p class="page-subtitle">
                Enter vehicle specifications to estimate fair market price using the trained XGBoost pipeline.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("manual_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            mp_brand = st.selectbox("Brand", list(VALID_BRANDS), index=VALID_BRANDS.index("Hyundai"), key="mp_brand")
            mp_model = st.selectbox("Model", list(VALID_MODELS), index=VALID_MODELS.index("Creta"), key="mp_model")
            mp_body = st.selectbox("Body Type", list(VALID_BODY_TYPES), index=VALID_BODY_TYPES.index("SUV"), key="mp_body")
            mp_year = st.number_input("Manufacturing Year", 2010, 2026, 2022, key="mp_year")
        with c2:
            mp_km = st.number_input("Kilometres Driven", 0, 300000, 35000, key="mp_km")
            mp_fuel = st.selectbox("Fuel Type", list(VALID_FUEL_TYPES), index=VALID_FUEL_TYPES.index("Petrol"), key="mp_fuel")
            mp_trans = st.selectbox("Transmission", list(VALID_TRANSMISSIONS), index=VALID_TRANSMISSIONS.index("Manual"), key="mp_trans")
            mp_owners = st.selectbox("Owner Count", [1, 2, 3, 4], key="mp_owners")
        with c3:
            mp_engine = st.number_input("Engine CC", 600, 5000, 1497, key="mp_engine")
            mp_city = st.selectbox("Registration City", list(VALID_CITIES), index=VALID_CITIES.index("Kochi"), key="mp_city")
            mp_state = st.selectbox("Registration State", list(VALID_STATES), index=VALID_STATES.index("Kerala"), key="mp_state")

        b1, b2 = st.columns([3, 1])
        with b1:
            predict_clicked = st.form_submit_button("Predict Car Price", use_container_width=True)
        with b2:
            reset_mp = st.form_submit_button("Reset Form", use_container_width=True)

    if reset_mp:
        st.session_state.manual_pred_result = None
        for k in ("mp_brand", "mp_model", "mp_body", "mp_year", "mp_km", "mp_fuel", "mp_trans", "mp_owners", "mp_engine", "mp_city", "mp_state"):
            st.session_state.pop(k, None)
        st.rerun()

    if predict_clicked:
        car_data = {
            "brand": mp_brand,
            "model": mp_model,
            "body_type": mp_body,
            "manufacturing_year": int(mp_year),
            "kilometres_driven": float(mp_km),
            "fuel_type": mp_fuel,
            "transmission": mp_trans,
            "owner_count": int(mp_owners),
            "engine_cc": float(mp_engine),
            "registration_city": mp_city,
            "registration_state": mp_state,
            "km_per_year": float(mp_km) / max(datetime.now().year - int(mp_year), 1),
            "owner_category": OWNER_CATEGORY_MAP[int(mp_owners)],
        }
        try:
            with st.spinner("Running XGBoost price prediction..."):
                predicted = predict_car_price(car_data)
            st.session_state.manual_pred_result = {"predicted_price": predicted, "car_data": car_data}
            st.session_state.analysis_history.append(
                {
                    "Type": "Price Prediction",
                    "Vehicle": f"{mp_year} {mp_brand} {mp_model}",
                    "Predicted (₹)": f"₹{predicted:,.0f}",
                    "Status": "Estimated",
                }
            )
        except ValueError as ve:
            st.error(f"Invalid input: {ve}")
        except Exception:
            logger.exception("Manual price prediction failed")
            st.error("Unable to predict car price right now. Please try again.")

    if st.session_state.manual_pred_result:
        res = st.session_state.manual_pred_result
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Predicted Fair Price (XGBoost)</div>
                <p class="kpi-value">₹{res['predicted_price']:,.0f}</p>
                <div class="kpi-sub">Experimental estimate from 6,500-row synthetic dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Entered Vehicle Details", expanded=True):
            car_data = res["car_data"]

            vehicle_details = [
                {"Vehicle Specification": "Brand", "Value": car_data["brand"]},
                {"Vehicle Specification": "Model", "Value": car_data["model"]},
                {"Vehicle Specification": "Body Type", "Value": car_data["body_type"]},
                {"Vehicle Specification": "Manufacturing Year", "Value": car_data["manufacturing_year"]},
                {"Vehicle Specification": "Kilometres Driven", "Value": f'{car_data["kilometres_driven"]:,.0f} km'},
                {"Vehicle Specification": "Fuel Type", "Value": car_data["fuel_type"]},
                {"Vehicle Specification": "Transmission", "Value": car_data["transmission"]},
                {"Vehicle Specification": "Owner Count", "Value": car_data["owner_count"]},
                {"Vehicle Specification": "Engine Capacity", "Value": f'{car_data["engine_cc"]:,.0f} CC'},
                {"Vehicle Specification": "Registration City", "Value": car_data["registration_city"]},
                {"Vehicle Specification": "Registration State", "Value": car_data["registration_state"]},
                {"Vehicle Specification": "KM Per Year", "Value": f'{car_data["km_per_year"]:,.0f} km'},
                {"Vehicle Specification": "Owner Category", "Value": car_data["owner_category"]},
            ]

            # Convert mixed values to strings to prevent PyArrow type errors.
            for detail in vehicle_details:
                detail["Value"] = str(detail["Value"])

            st.table(vehicle_details)


# ==========================================
# 4. DEAL ANALYZER
# ==========================================

elif page == "Deal Analyzer":
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Used-Car Deal Analyzer</h1>
            <p class="page-subtitle">
                Evaluate whether a seller's asking price is a good deal and compute full loan repayment metrics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("deal_analyzer_form"):
        st.markdown("#### Vehicle Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            da_brand = st.selectbox("Brand", list(VALID_BRANDS), index=VALID_BRANDS.index("Hyundai"), key="da_brand")
            da_model = st.selectbox("Model", list(VALID_MODELS), index=VALID_MODELS.index("Creta"), key="da_model")
            da_year = st.number_input("Manufacturing Year", 2010, 2026, 2022, key="da_year")
            da_fuel = st.selectbox("Fuel Type", list(VALID_FUEL_TYPES), index=VALID_FUEL_TYPES.index("Petrol"), key="da_fuel")
        with c2:
            da_body = st.selectbox("Body Type", list(VALID_BODY_TYPES), index=VALID_BODY_TYPES.index("SUV"), key="da_body")
            da_km = st.number_input("Kilometres Driven", 0, 300000, 35000, key="da_km")
            da_trans = st.selectbox("Transmission", list(VALID_TRANSMISSIONS), index=VALID_TRANSMISSIONS.index("Manual"), key="da_trans")
            da_owners = st.selectbox("Owner Count", [1, 2, 3, 4], key="da_owners")
        with c3:
            da_engine = st.number_input("Engine CC", 600, 5000, 1497, key="da_engine")
            da_city = st.selectbox("Registration City", list(VALID_CITIES), index=VALID_CITIES.index("Kochi"), key="da_city")
            da_state = st.selectbox("Registration State", list(VALID_STATES), index=VALID_STATES.index("Kerala"), key="da_state")
            da_listed = st.number_input("Listed Price (₹)", 10000, 10000000, 850000, key="da_listed")

        st.divider()
        st.markdown("#### Loan Details")
        l1, l2, l3 = st.columns(3)
        with l1:
            da_dp = st.number_input("Down Payment (₹)", 0, 10000000, 200000, key="da_dp")
        with l2:
            da_rate = st.number_input("Annual Interest Rate (%)", 0.0, 30.0, 9.5, key="da_rate")
        with l3:
            da_years = st.number_input("Loan Tenure (Years)", 1, 10, 5, key="da_years")

        b1, b2 = st.columns([3, 1])
        with b1:
            analyze_clicked = st.form_submit_button("Analyze Deal", use_container_width=True)
        with b2:
            reset_da = st.form_submit_button("Reset Form", use_container_width=True)

    if reset_da:
        st.session_state.deal_result_state = None
        for k in ("da_brand", "da_model", "da_year", "da_fuel", "da_body", "da_km", "da_trans", "da_owners", "da_engine", "da_city", "da_state", "da_listed", "da_dp", "da_rate", "da_years"):
            st.session_state.pop(k, None)
        st.rerun()

    if analyze_clicked:
        if da_dp >= da_listed:
            st.error("Down payment must be less than the listed price.")
        else:
            car_data = {
                "brand": da_brand,
                "model": da_model,
                "body_type": da_body,
                "manufacturing_year": int(da_year),
                "kilometres_driven": float(da_km),
                "fuel_type": da_fuel,
                "transmission": da_trans,
                "owner_count": int(da_owners),
                "engine_cc": float(da_engine),
                "registration_city": da_city,
                "registration_state": da_state,
                "km_per_year": float(da_km) / max(datetime.now().year - int(da_year), 1),
                "owner_category": OWNER_CATEGORY_MAP[int(da_owners)],
            }
            try:
                with st.spinner("Running LangGraph deal analysis..."):
                    wf_result = car_advisor_agent.invoke(
                        {
                            "car_data": car_data,
                            "listed_price": float(da_listed),
                            "down_payment": float(da_dp),
                            "interest": float(da_rate),
                            "years": int(da_years),
                        }
                    )
                    emi_info = calculate_emi_details(float(da_listed), float(da_dp), float(da_rate), int(da_years))
                st.session_state.deal_result_state = {
                    "wf": wf_result,
                    "emi_info": emi_info,
                    "listed_price": float(da_listed),
                }
                st.session_state.analysis_history.append(
                    {
                        "Type": "Deal Analysis",
                        "Vehicle": f"{da_year} {da_brand} {da_model}",
                        "Predicted (₹)": f"₹{wf_result['predicted_price']:,.0f}",
                        "Status": wf_result["deal_result"]["status"],
                    }
                )
            except ValueError as ve:
                st.error(f"Invalid input: {ve}")
            except Exception:
                logger.exception("Deal analysis failed")
                st.error("Unable to complete deal analysis right now. Please try again.")

    if st.session_state.deal_result_state:
        wf = st.session_state.deal_result_state["wf"]
        emi_info = st.session_state.deal_result_state["emi_info"]
        listed = st.session_state.deal_result_state["listed_price"]
        deal = wf["deal_result"]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Predicted Price</div>'
                f'<p class="kpi-value">₹{wf["predicted_price"]:,.0f}</p></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Listed Price</div>'
                f'<p class="kpi-value">₹{listed:,.0f}</p></div>',
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Deal Status</div>'
                f'<div style="margin-top:6px;">{_deal_badge_html(deal["status"])}</div>'
                f'<div class="kpi-sub">{deal["percentage"]:.2f}% variance</div></div>',
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Price Difference</div>'
                f'<p class="kpi-value">₹{deal["difference"]:,.0f}</p></div>',
                unsafe_allow_html=True,
            )

        f1, f2, f3 = st.columns(3)
        with f1:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Monthly EMI</div>'
                f'<p class="kpi-value">₹{emi_info["monthly_emi_inr"]:,.0f}</p></div>',
                unsafe_allow_html=True,
            )
        with f2:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Total Interest</div>'
                f'<p class="kpi-value">₹{emi_info["total_interest_inr"]:,.0f}</p></div>',
                unsafe_allow_html=True,
            )
        with f3:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Total Repayment</div>'
                f'<p class="kpi-value">₹{emi_info["total_payment_inr"]:,.0f}</p></div>',
                unsafe_allow_html=True,
            )


# ==========================================
# 5. CAR COMPARISON
# ==========================================

elif page == "Car Comparison":
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Car Comparison</h1>
            <p class="page-subtitle">
                Compare two used-car models side by side using the 6,500-row synthetic dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("car_comparison_form"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Car 1")
            cmp_b1 = st.selectbox("Brand 1", list(VALID_BRANDS), index=VALID_BRANDS.index("Hyundai"), key="cmp_b1")
            cmp_m1 = st.selectbox("Model 1", list(VALID_MODELS), index=VALID_MODELS.index("Creta"), key="cmp_m1")
        with c2:
            st.markdown("#### Car 2")
            cmp_b2 = st.selectbox("Brand 2", list(VALID_BRANDS), index=VALID_BRANDS.index("Kia"), key="cmp_b2")
            cmp_m2 = st.selectbox("Model 2", list(VALID_MODELS), index=VALID_MODELS.index("Seltos"), key="cmp_m2")

        f1, f2 = st.columns(2)
        with f1:
            cmp_fuel = st.selectbox("Filter by Fuel (Optional)", ["All", *VALID_FUEL_TYPES], key="cmp_fuel")
        with f2:
            cmp_budget = st.number_input("Max Budget INR (0 = No Limit)", 0, 10000000, 0, key="cmp_budget")

        b1, b2 = st.columns([3, 1])
        with b1:
            compare_clicked = st.form_submit_button("Compare Cars", use_container_width=True)
        with b2:
            reset_cmp = st.form_submit_button("Reset Form", use_container_width=True)

    if reset_cmp:
        st.session_state.compare_result_state = None
        for k in ("cmp_b1", "cmp_m1", "cmp_b2", "cmp_m2", "cmp_fuel", "cmp_budget"):
            st.session_state.pop(k, None)
        st.rerun()

    if compare_clicked:
        try:
            fuel_arg = None if cmp_fuel == "All" else cmp_fuel
            budget_arg = float(cmp_budget) if cmp_budget > 0 else None
            st.session_state.compare_result_state = compare_cars(
                cmp_b1, cmp_m1, cmp_b2, cmp_m2, max_budget_inr=budget_arg, fuel_type=fuel_arg
            )
        except ValueError as ve:
            st.error(f"Invalid comparison input: {ve}")
        except Exception:
            logger.exception("Car comparison failed")
            st.error("Unable to compare cars right now. Please try again.")

    if st.session_state.compare_result_state:
        cmp_res = st.session_state.compare_result_state
        car1, car2 = cmp_res["car_1"], cmp_res["car_2"]
        col1, col2 = st.columns(2)
        for col, car in zip([col1, col2], [car1, car2]):
            with col:
                st.markdown(f'<div class="saas-card"><h4>{car["brand"]} {car["model"]}</h4></div>', unsafe_allow_html=True)
                if car["matching_listings"] == 0:
                    st.warning(car.get("message", "No matching records found."))
                else:
                    st.metric("Matching Synthetic Records", car["matching_listings"])
                    st.metric("Average Price", f"₹{car['avg_price_inr']:,.0f}")
                    st.write(f"**Price Range:** ₹{car['min_price_inr']:,.0f} – ₹{car['max_price_inr']:,.0f}")
                    st.write(f"**Average Kilometres:** {car['avg_kilometres']:,.0f} km")
                    st.write(f"**Years:** {car['year_range']}")
                    st.write(f"**Fuels:** {', '.join(car['available_fuels'])}")
        st.caption(cmp_res["disclaimer"])


# ==========================================
# 6. FINANCIAL CALCULATOR
# ==========================================

elif page == "Financial Calculator":
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Financial &amp; Ownership Calculator</h1>
            <p class="page-subtitle">
                Calculate monthly loan EMIs, fuel running costs, and estimated ownership expenses.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_emi, tab_fuel = st.tabs(["EMI Calculator", "Fuel & Ownership Cost"])

    with tab_emi:
        with st.form("emi_calc_form"):
            e1, e2 = st.columns(2)
            with e1:
                fc_price = st.number_input("Car Price (₹)", 10000, 10000000, 850000, key="fc_price")
                fc_dp = st.number_input("Down Payment (₹)", 0, 10000000, 200000, key="fc_dp")
            with e2:
                fc_rate = st.number_input("Annual Interest Rate (%)", 0.0, 30.0, 9.5, key="fc_rate")
                fc_years = st.number_input("Loan Tenure (Years)", 1, 10, 5, key="fc_years")

            b1, b2 = st.columns([3, 1])
            with b1:
                emi_clicked = st.form_submit_button("Calculate EMI", use_container_width=True)
            with b2:
                reset_emi = st.form_submit_button("Reset Form", use_container_width=True)

        if reset_emi:
            st.session_state.emi_calc_result = None
            for k in ("fc_price", "fc_dp", "fc_rate", "fc_years"):
                st.session_state.pop(k, None)
            st.rerun()

        if emi_clicked:
            try:
                st.session_state.emi_calc_result = calculate_emi_details(
                    float(fc_price), float(fc_dp), float(fc_rate), int(fc_years)
                )
            except ValueError as ve:
                st.error(f"Invalid input: {ve}")
            except Exception:
                logger.exception("EMI calculation failed")
                st.error("Unable to calculate EMI right now.")

        if st.session_state.emi_calc_result:
            er = st.session_state.emi_calc_result
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Monthly EMI", f"₹{er['monthly_emi_inr']:,.2f}")
            c2.metric("Loan Amount", f"₹{er['loan_amount_inr']:,.0f}")
            c3.metric("Total Interest", f"₹{er['total_interest_inr']:,.0f}")
            c4.metric("Total Repayment", f"₹{er['total_payment_inr']:,.0f}")

    with tab_fuel:
        with st.form("fuel_calc_form"):
            f1, f2 = st.columns(2)
            with f1:
                fl_km = st.number_input("Monthly Distance (km)", 0, 20000, 1200, key="fl_km")
                fl_type = st.selectbox("Fuel Type", list(VALID_FUEL_TYPES), index=VALID_FUEL_TYPES.index("Petrol"), key="fl_type")
            with f2:
                fl_mileage = st.number_input("Custom Mileage (km/unit, 0 = Default)", 0.0, 100.0, 0.0, key="fl_mileage")
                fl_maint = st.number_input("Estimated Annual Insurance & Maintenance (₹)", 0, 500000, 25000, key="fl_maint")

            b1, b2 = st.columns([3, 1])
            with b1:
                fuel_clicked = st.form_submit_button("Calculate Fuel & Ownership Cost", use_container_width=True)
            with b2:
                reset_fuel = st.form_submit_button("Reset Form", use_container_width=True)

        if reset_fuel:
            st.session_state.fuel_calc_result = None
            for k in ("fl_km", "fl_type", "fl_mileage", "fl_maint"):
                st.session_state.pop(k, None)
            st.rerun()

        if fuel_clicked:
            try:
                mileage_arg = float(fl_mileage) if fl_mileage > 0 else None
                fuel_res = calculate_fuel_cost(float(fl_km), fl_type, mileage_kmpl=mileage_arg)
                fuel_res["annual_maintenance_inr"] = float(fl_maint)
                fuel_res["annual_ownership_cost_inr"] = round(fuel_res["annual_fuel_cost_inr"] + float(fl_maint), 2)
                fuel_res["monthly_ownership_cost_inr"] = round(fuel_res["annual_ownership_cost_inr"] / 12, 2)
                st.session_state.fuel_calc_result = fuel_res
            except ValueError as ve:
                st.error(f"Invalid input: {ve}")
            except Exception:
                logger.exception("Fuel calculation failed")
                st.error("Unable to calculate fuel cost right now.")

        if st.session_state.fuel_calc_result:
            fr = st.session_state.fuel_calc_result
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Cost per km", f"₹{fr['cost_per_km_inr']:.2f}")
            c2.metric("Monthly Fuel Cost", f"₹{fr['monthly_fuel_cost_inr']:,.0f}")
            c3.metric("Monthly Ownership Cost", f"₹{fr['monthly_ownership_cost_inr']:,.0f}")
            c4.metric("Annual Ownership Cost", f"₹{fr['annual_ownership_cost_inr']:,.0f}")
            st.caption(fr["note"])


# ==========================================
# GLOBAL FOOTER
# ==========================================

_render_global_footer()