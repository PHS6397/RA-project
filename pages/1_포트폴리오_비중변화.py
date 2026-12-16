# -*- coding: utf-8 -*-
"""포트폴리오 비중 변화 페이지.

- 산업 섹터별 비중을 원그래프로 보여주고, 아래 슬라이더를 좌우로 끌면 날짜별로 바뀐다.
- 섹터 조각을 클릭하면 오른쪽에 그 섹터에 담긴 종목 원그래프가 나온다.

데이터: app.py 백테스트가 저장한 '포트폴리오_일별비중.csv' (save_result가 만든다).
단독 실행: streamlit run "pages/1_포트폴리오_비중변화.py"
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# app.py의 상수 (app.py를 import하면 팩터 모듈까지 읽으므로 이름만 맞춰 둔다)
WEIGHTS_CSV = "포트폴리오_일별비중.csv"
SECTOR_COL = "업종명"
BOND_SECTOR = "채권"
RESULT_DIRS = {
    "v0 기본": ROOT / "포트폴리오_백테스트결과",
    "v1 보유 가산": ROOT / "포트폴리오_백테스트결과_v1",
    "v2 연속 상위 누진": ROOT / "포트폴리오_백테스트결과_v2",
}
VERSION_KEYS = {"v0 기본": "v0", "v1 보유 가산": "v1", "v2 연속 상위 누진": "v2"}
FREQ = {"리밸런싱일만": None, "월말": "ME", "주말": "W-FRI", "매일": "D"}
SECTOR_SEL_KEY = "selected_sector"

st.set_page_config(page_title="포트폴리오 비중 변화", page_icon=":material/pie_chart:", layout="wide")


# -----------------------------------------------------------------------------
# 데이터
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="비중 이력을 읽는 중...")
def load_weights(path: str, mtime: float) -> pd.DataFrame:  # mtime: 파일이 바뀌면 캐시 무효화
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"종목코드": str})
    df["일자"] = pd.to_datetime(df["일자"])
    df["종목명"] = df["종목명"].fillna(df["종목코드"])
    return df


def run_and_save(version: str) -> None:
    """app.py 백테스트를 실행하고 결과를 저장한다 (팩터 모듈·데이터가 있어야 함)."""
    import app as engine

    log_box = st.empty()
    bar = st.progress(0.0)
    logs: list[str] = []

    def log(msg: str) -> None:
        logs.append(msg)
        log_box.code("\n".join(logs[-8:]))

    res = engine.run_from_config(engine.make_config(version), log=log,
                                 progress=lambda p, m: bar.progress(min(p, 1.0), text=m))
    engine.save_result(res)


def snapshot_dates(dates: pd.DatetimeIndex, rebal_dates: pd.DatetimeIndex, freq: str | None) -> list[pd.Timestamp]:
    """슬라이더에 올릴 날짜. 각 구간의 마지막 거래일 + 첫날·마지막날."""
    if freq is None:
        picked = rebal_dates if len(rebal_dates) else dates[:1]
    elif freq == "D":
        picked = dates
    else:
        picked = pd.Series(dates, index=dates).resample(freq).last().dropna()
    return sorted(set(pd.DatetimeIndex(picked)) | {dates[0], dates[-1]})


def sector_colors(sectors: list[str]) -> dict[str, str]:
    """날짜가 바뀌어도 섹터 색이 그대로 유지되도록 고정 매핑."""
    palette = px.colors.qualitative.Set3 + px.colors.qualitative.Pastel + px.colors.qualitative.Set2
    others = sorted(s for s in sectors if s != BOND_SECTOR)
    colors = {s: palette[i % len(palette)] for i, s in enumerate(others)}
    colors[BOND_SECTOR] = "#B0B0B0"
    return colors


# -----------------------------------------------------------------------------
# 사이드바: 데이터 선택
# -----------------------------------------------------------------------------
st.title("포트폴리오 비중 변화")

with st.sidebar:
    st.header("데이터")
    version_label = st.selectbox("백테스트 버전", list(RESULT_DIRS))
    folder = Path(st.text_input("결과 폴더", str(RESULT_DIRS[version_label])))
    csv_path = folder / WEIGHTS_CSV
    if st.button("백테스트 실행 후 저장", icon=":material/play_arrow:",
                 help="app.py로 백테스트를 돌려 비중 이력을 새로 만듭니다. 시간이 걸릴 수 있습니다."):
        try:
            run_and_save(VERSION_KEYS[version_label])
            st.cache_data.clear()
            st.rerun()
        except Exception as e:  # 모듈·데이터가 없는 환경 등
            st.error(f"백테스트 실행 실패: {e}")

if not csv_path.is_file():
    st.info(f"`{csv_path}` 파일이 없습니다. 사이드바의 **백테스트 실행 후 저장**을 누르거나, "
            f"app.py의 `save_result()`로 결과를 저장한 폴더를 지정하세요.", icon=":material/info:")
    st.stop()

weights = load_weights(str(csv_path), csv_path.stat().st_mtime)
rebal_csv = folder / "포트폴리오_리밸런싱이력.csv"
rebal_dates = (pd.DatetimeIndex(pd.read_csv(rebal_csv, encoding="utf-8-sig", usecols=["일자"])["일자"])
               if rebal_csv.is_file() else pd.DatetimeIndex([]))

with st.sidebar:
    st.header("표시 옵션")
    freq_label = st.segmented_control("슬라이더 간격", list(FREQ), default="월말")
    include_bond = st.toggle("채권 포함", value=True)
    basis_total = st.toggle("종목 그래프를 전체 대비 비중으로", value=False,
                            help="끄면 선택한 섹터 안에서의 비중(합 100%)으로 보여줍니다.")

all_dates = pd.DatetimeIndex(sorted(weights["일자"].unique()))
slider_dates = snapshot_dates(all_dates, rebal_dates[rebal_dates.isin(all_dates)], FREQ[freq_label or "월말"])
colors = sector_colors(weights[SECTOR_COL].unique().tolist())

# -----------------------------------------------------------------------------
# 시간 슬라이더
# -----------------------------------------------------------------------------
date = st.select_slider(
    "기준일 (좌우로 드래그)",
    options=slider_dates,
    value=slider_dates[-1],
    format_func=lambda d: d.strftime("%Y-%m-%d"),
)

day = weights[weights["일자"] == date]
if not include_bond:
    day = day[day[SECTOR_COL] != BOND_SECTOR]
if day.empty:
    st.warning("이 날짜에는 보유 종목이 없습니다.")
    st.stop()

by_sector = day.groupby(SECTOR_COL, as_index=False).agg(비중=("비중", "sum"), 종목수=("종목코드", "size"))
# 섹터 순서를 고정(이름순, 채권 맨 뒤)해 슬라이더를 움직여도 조각 위치가 크게 튀지 않게 한다
by_sector["_order"] = by_sector[SECTOR_COL].eq(BOND_SECTOR)
by_sector = by_sector.sort_values(["_order", SECTOR_COL]).drop(columns="_order").reset_index(drop=True)
share = by_sector["비중"] / by_sector["비중"].sum()

# 선택한 섹터가 이 날짜에 없으면 해제
if st.session_state.get(SECTOR_SEL_KEY) not in set(by_sector[SECTOR_COL]):
    st.session_state[SECTOR_SEL_KEY] = None
selected = st.session_state[SECTOR_SEL_KEY]

# -----------------------------------------------------------------------------
# 원그래프
# -----------------------------------------------------------------------------
def on_sector_click() -> None:
    points = st.session_state["sector_pie"].selection.get("points", [])
    if not points:
        return
    p = points[0]
    label = p.get("label")
    if label is None and p.get("customdata"):
        cd = p["customdata"]
        label = cd[0] if isinstance(cd, list) else cd
    if label is None:
        idx = p.get("point_number", p.get("point_index"))
        sectors = st.session_state.get("_pie_sectors", [])
        label = sectors[idx] if idx is not None and idx < len(sectors) else None
    if label is not None:
        st.session_state[SECTOR_SEL_KEY] = label


st.session_state["_pie_sectors"] = by_sector[SECTOR_COL].tolist()

c1, c2, c3 = st.columns(3)
c1.metric("기준일", date.strftime("%Y-%m-%d"))
c2.metric("보유 섹터 수", f"{(by_sector[SECTOR_COL] != BOND_SECTOR).sum()}개")
c3.metric("보유 종목 수", f"{(day[SECTOR_COL] != BOND_SECTOR).sum()}개")

left, right = st.columns(2)

with left:
    with st.container(border=True):
        st.subheader("섹터별 비중")
        st.caption("조각을 클릭하면 오른쪽에 그 섹터의 종목 구성이 나옵니다.")
        pulls = [0.08 if s == selected else 0 for s in by_sector[SECTOR_COL]]
        fig = go.Figure(go.Pie(
            labels=by_sector[SECTOR_COL], values=share, customdata=by_sector[[SECTOR_COL, "종목수"]].values,
            sort=False, direction="clockwise", hole=0.35, pull=pulls,
            marker=dict(colors=[colors[s] for s in by_sector[SECTOR_COL]], line=dict(color="white", width=1)),
            textinfo="label+percent", textposition="inside", insidetextorientation="radial",
            hovertemplate="<b>%{label}</b><br>비중 %{percent}<br>종목 %{customdata[1]}개<extra></extra>",
        ))
        fig.update_layout(height=520, margin=dict(t=10, b=10, l=10, r=10), showlegend=False,
                          uniformtext=dict(minsize=10, mode="hide"))
        st.plotly_chart(fig, key="sector_pie", on_select=on_sector_click, selection_mode="points",
                        width="stretch")

        # 클릭이 잘 안 될 때를 위한 보조 선택
        st.pills("섹터 선택", by_sector[SECTOR_COL].tolist(), key=SECTOR_SEL_KEY)

with right:
    with st.container(border=True):
        if not selected:
            st.subheader("종목 구성")
            st.info("왼쪽 원그래프에서 섹터를 클릭하세요.", icon=":material/touch_app:")
        else:
            stocks = day[day[SECTOR_COL] == selected].sort_values("비중", ascending=False)
            sec_total = stocks["비중"].sum()
            port_total = day["비중"].sum()
            stocks = stocks.assign(섹터내비중=stocks["비중"] / sec_total, 전체비중=stocks["비중"] / port_total)
            st.subheader(f"{selected} 종목 구성")
            st.caption(f"섹터 비중 {sec_total / port_total:.1%} · {len(stocks)}종목")

            vals = stocks["전체비중"] if basis_total else stocks["섹터내비중"]
            if basis_total:  # 전체 대비로 볼 때는 나머지를 회색 '기타 섹터'로 채운다
                labels = stocks["종목명"].tolist() + ["(다른 섹터)"]
                vals = vals.tolist() + [1 - sec_total / port_total]
                cd = stocks[["종목코드", "섹터내비중", "전체비중"]].values.tolist() + [["", None, 1 - sec_total / port_total]]
            else:
                labels = stocks["종목명"].tolist()
                cd = stocks[["종목코드", "섹터내비중", "전체비중"]].values.tolist()
            base = colors[selected]
            stock_colors = px.colors.n_colors(px.colors.hex_to_rgb(base) if base.startswith("#") else
                                              px.colors.unlabel_rgb(base), (70, 70, 90), max(len(stocks), 2) + 2)
            stock_colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in stock_colors][:len(stocks)]
            if basis_total:
                stock_colors.append("#EEEEEE")
            sfig = go.Figure(go.Pie(
                labels=labels, values=vals, customdata=cd, sort=False, direction="clockwise", hole=0.35,
                marker=dict(colors=stock_colors, line=dict(color="white", width=1)),
                textinfo="label+percent", textposition="inside",
                hovertemplate="<b>%{label}</b> %{customdata[0]}<br>섹터 내 %{customdata[1]:.1%}"
                              "<br>전체 %{customdata[2]:.2%}<extra></extra>",
            ))
            sfig.update_layout(height=520, margin=dict(t=10, b=10, l=10, r=10), showlegend=False,
                               uniformtext=dict(minsize=10, mode="hide"))
            st.plotly_chart(sfig, key="stock_pie", width="stretch")

            st.dataframe(
                stocks[["종목코드", "종목명", "섹터내비중", "전체비중"]],
                hide_index=True, width="stretch",
                column_config={
                    "섹터내비중": st.column_config.ProgressColumn("섹터 내 비중", format="percent", min_value=0, max_value=1),
                    "전체비중": st.column_config.NumberColumn("전체 비중", format="percent"),
                },
            )

# -----------------------------------------------------------------------------
# 섹터 비중 추이 (현재 기준일 표시)
# -----------------------------------------------------------------------------
with st.expander("섹터 비중 추이 전체 보기", icon=":material/stacked_line_chart:"):
    hist = weights if include_bond else weights[weights[SECTOR_COL] != BOND_SECTOR]
    hist = hist[hist["일자"].isin(slider_dates)].groupby(["일자", SECTOR_COL])["비중"].sum().unstack(fill_value=0)
    hist = hist.div(hist.sum(axis=1), axis=0)
    area = px.area(hist, x=hist.index, y=hist.columns, color_discrete_map=colors,
                   labels={"value": "비중", "x": "일자", SECTOR_COL: "섹터"})
    area.add_vline(x=date, line_dash="dash", line_color="black")
    area.update_layout(height=420, yaxis_tickformat=".0%", margin=dict(t=10, b=10), hovermode="x unified")
    st.plotly_chart(area, width="stretch")
