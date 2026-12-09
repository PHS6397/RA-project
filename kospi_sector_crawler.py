#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KOSPI 구성종목 x 업종 월별 스냅샷 수집기
========================================

한국거래소 정보데이터시스템(data.krx.co.kr)의 [12025] 업종분류현황 화면의
내부 JSON API를 호출하여, 지정한 기간의 매월 말일(가장 가까운 거래일) 기준
KOSPI 상장 전 종목의 업종(KRX 표준업종분류) 스냅샷을 CSV로 수집한다.
(KOSDAQ은 수집하지 않는다.)

[중요 - 2026년 2월 KRX 사이트 개편 이후 데이터 조회에 로그인(무료 가입)이 필수]
따라서 이 스크립트를 실행하려면 KRX 계정이 필요하다.
  1) https://data.krx.co.kr 에서 무료 회원가입
  2) 실행:
       python kospi_sector_crawler.py --start 2015-01
     - 첫 실행에서 아이디/비밀번호를 입력하면 Windows 자격 증명 관리자(keyring)에
       저장되어 이후 실행에서는 입력하지 않아도 된다. 저장 삭제: --forget-auth
     - 환경변수 KRX_ID / KRX_PW 를 설정하면 그 값을 우선 사용한다(저장하지 않음).
     - 로그인은 실행당 정확히 1회만 시도한다. 30분 내 3회 실패하면 계정 잠금 방지를
       위해 30분간 로그인을 시도하지 않는다.

사용 예
-------
    # 2015-01 ~ 직전 완료 월까지 수집(기본값)
    python kospi_sector_crawler.py

    # 기간 지정
    python kospi_sector_crawler.py --start 2015-01 --end 2026-11

    # 출력 디렉터리 지정 / 이미 받은 월도 강제 재수집
    python kospi_sector_crawler.py --outdir ./out --force

    # 저장된 자격 증명 삭제
    python kospi_sector_crawler.py --forget-auth

출력 파일
---------
    {outdir}/monthly/YYYY-MM.csv                     : 월별 스냅샷(재개용)
    {outdir}/KOSPI_sector_monthly_{기간}.csv          : 통합 롱포맷
    {outdir}/KOSPI_sector_summary.csv                 : 월 x 업종 종목수 요약(피벗)

컬럼: 기준일자, 기준월, 종목코드, 종목명, 시장구분, 업종명, 종가, 대비, 등락률, 시가총액

주의사항
--------
* 2026-10-26 도입된 KRX 산업분류체계(KRICS) 이후 일자는 업종명 체계가
  기존 표준업종분류와 다를 수 있다. 스크립트는 KRX가 반환하는 값을 그대로 기록한다.
* 데이터 API 요청 사이 기본 15초 간격을 적용한다. 차단/인증 오류는 자동 재시도하지
  않고 즉시 중단한다. 휴일이 아닌 데도 연속 3개월 빈 결과가 오면(빈 응답 형태의 요청
  제한이 의심되면) 추가 요청 없이 중단한다.
* 월별 CSV를 즉시 저장하므로 중단 후 재실행하면 이미 완료된 월은 건너뛴다.
* 요구 라이브러리: requests, pandas  (pip install requests pandas)
  자격 증명 저장에는 keyring(Anaconda 기본 포함)을 사용한다.
"""

from __future__ import annotations

import argparse
import calendar
import getpass
import json
import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

# ----------------------------------------------------------------------------
# 상수 / 엔드포인트
# ----------------------------------------------------------------------------
BASE = "https://data.krx.co.kr"
LOGIN_PAGE = f"{BASE}/contents/MDC/COMS/client/MDCCOMS001.cmd"
LOGIN_JSP = f"{BASE}/contents/MDC/COMS/client/view/login.jsp?site=mdc"
LOGIN_URL = f"{BASE}/contents/MDC/COMS/client/MDCCOMS001D1.cmd"
JSON_URL = f"{BASE}/comm/bldAttendant/getJsonData.cmd"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# [12025] 업종분류현황
BLD_SECTOR = "dbms/MDC/STAT/standard/MDCSTAT03901"

# KOSPI 전용 (mktId: STK=코스피, KSQ=코스닥)
MKT_ID = "STK"
# 응답의 시장구분 값에서 코스피 종목을 식별하는 패턴 (방어 필터용)
KOSPI_MARKET_PATTERN = re.compile(r"코스피|KOSPI|STK", re.IGNORECASE)

SESSION_TTL = 3600  # 로그인 세션 유효(초)

# KRX 요청 안전 설정
DEFAULT_REQUEST_INTERVAL = 15.0   # 데이터 조회 요청 사이 최소 대기(초)
MAX_NETWORK_RETRIES = 2           # 일시적 네트워크 오류 재시도 횟수
RETRY_BACKOFF_SECONDS = (30, 60)  # 재시도 전 대기(초)
MAX_CONSECUTIVE_EMPTY = 3         # 연속 N개월 빈 결과이면 요청 제한으로 보고 중단

# 자격 증명 저장 / 로그인 실패 가드
KEYRING_SERVICE = "data.krx.co.kr"
AUTH_STATE_FILE = Path.home() / ".krx_crawler_auth.json"
LOGIN_FAILURE_WINDOW = 1800  # 로그인 실패 집계 창(초) = 30분
LOGIN_FAILURE_LIMIT = 3      # 창 내 최대 허용 실패 횟수


# ----------------------------------------------------------------------------
# 자격 증명 / 로그인 실패 기록
# ----------------------------------------------------------------------------
def load_auth_state() -> dict:
    try:
        return json.loads(AUTH_STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_auth_state(state: dict) -> None:
    try:
        AUTH_STATE_FILE.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        print(f"인증 상태 파일 저장 실패(무시하고 진행): {exc}")


def load_keyring():
    """keyring 모듈(없으면 None). Windows에서는 자격 증명 관리자 백엔드를 쓴다."""
    try:
        import keyring
        return keyring
    except Exception:
        return None


def load_saved_credentials(user_id: str | None = None) -> tuple[str | None, str | None]:
    """저장된 자격 증명 (아이디, 비밀번호). 없으면 (None, None)."""
    kr = load_keyring()
    if kr is None:
        return None, None
    saved_id = user_id or load_auth_state().get("krx_id")
    if not saved_id:
        return None, None
    try:
        return saved_id, kr.get_password(KEYRING_SERVICE, saved_id)
    except Exception:
        return saved_id, None


def save_credentials(user_id: str, user_pw: str) -> bool:
    """비밀번호는 자격 증명 관리자에, 아이디는 상태 파일에 저장한다."""
    kr = load_keyring()
    if kr is None:
        return False
    try:
        kr.set_password(KEYRING_SERVICE, user_id, user_pw)
    except Exception:
        return False
    state = load_auth_state()
    state["krx_id"] = user_id
    save_auth_state(state)
    return True


def forget_saved_credentials() -> None:
    state = load_auth_state()
    user_id = state.pop("krx_id", None)
    kr = load_keyring()
    if kr and user_id:
        try:
            kr.delete_password(KEYRING_SERVICE, user_id)
        except Exception:
            pass
    save_auth_state(state)
    print("저장된 KRX 자격 증명을 삭제했습니다." if user_id
          else "저장된 KRX 자격 증명이 없습니다.")


# ----------------------------------------------------------------------------
# KRX 클라이언트 (로그인 + 업종분류 조회)
# ----------------------------------------------------------------------------
class AuthError(Exception):
    """로그인 세션 만료/미인증."""


class BlockedError(RuntimeError):
    """KRX 접근 차단 또는 과도한 요청으로 판단되는 응답."""


def is_block_response(resp: requests.Response) -> bool:
    """KRX 차단 페이지/요청 제한 응답인지 판별한다."""
    url = (getattr(resp, "url", "") or "").lower()
    body = (getattr(resp, "text", "") or "")[:5000].lower()
    status = getattr(resp, "status_code", 0)

    markers = (
        "blockerror_01.jsp",
        "blockerror",
        "접근이 제한",
        "비정상적인 접근",
        "서비스 이용이 제한",
        "too many requests",
    )
    return status in (403, 429) or any(x in url or x in body for x in markers)


def response_json(resp: requests.Response, context: str) -> dict:
    """KRX 응답을 JSON으로 변환한다. 차단/HTML 응답이면 재시도하지 않고 중단한다."""
    if is_block_response(resp):
        print(f"\n[KRX 차단 응답 감지 - {context}]")
        print("HTTP 상태 코드:", resp.status_code)
        print("응답 URL:", resp.url)
        raise BlockedError(
            "KRX가 차단 또는 요청 제한 응답을 반환했습니다. "
            "추가 요청을 보내지 않고 중단합니다. 잠시 후 공식 사이트에서 접속 상태를 확인하세요."
        )

    try:
        data = resp.json()
    except requests.exceptions.JSONDecodeError as exc:
        print(f"\n[KRX 서버 응답 확인 - {context}]")
        print("HTTP 상태 코드:", resp.status_code)
        print("응답 형식:", resp.headers.get("Content-Type"))
        print("응답 URL:", resp.url)
        print("서버 응답 내용:")
        print(resp.text[:1000])
        raise RuntimeError(
            f"KRX {context} 응답이 JSON 형식이 아닙니다. "
            "요청을 반복하지 않고 중단합니다."
        ) from exc

    if not isinstance(data, dict):
        raise RuntimeError(f"KRX {context} 응답의 JSON 구조가 예상과 다릅니다.")
    return data


class KrxClient:
    def __init__(self, user_id: str | None = None, user_pw: str | None = None,
                 verbose: bool = True, request_interval: float = DEFAULT_REQUEST_INTERVAL):
        self.user_id = user_id or os.getenv("KRX_ID")
        self.user_pw = user_pw or os.getenv("KRX_PW")
        self.verbose = verbose
        self.session = requests.Session()
        self._login_at: float = 0.0
        self.request_interval = max(5.0, float(request_interval))
        self._last_data_request_at: float = 0.0
        self._prompted = False  # 이번 실행에서 직접 입력받았는지

    def _wait_before_data_request(self) -> None:
        """데이터 API 요청 사이 최소 간격을 강제한다."""
        now = time.monotonic()
        elapsed = now - self._last_data_request_at
        remaining = self.request_interval - elapsed
        if self._last_data_request_at and remaining > 0:
            if self.verbose:
                print(f"  요청 간격 확보: {remaining:.1f}초 대기")
            time.sleep(remaining)
        self._last_data_request_at = time.monotonic()

    def _check_http_response(self, resp: requests.Response, context: str) -> None:
        if is_block_response(resp):
            print(f"\n[KRX 차단 응답 감지 - {context}]")
            print("HTTP 상태 코드:", resp.status_code)
            print("응답 URL:", resp.url)
            raise BlockedError(
                "KRX 차단/요청 제한 응답입니다. 추가 요청 없이 즉시 중단합니다."
            )

    # ---------------- 로그인 ----------------
    def _recent_login_failures(self) -> list[float]:
        now = time.time()
        fails = load_auth_state().get("login_failures", [])
        return [t for t in fails if now - t < LOGIN_FAILURE_WINDOW]

    def _record_login_failure(self) -> None:
        state = load_auth_state()
        state["login_failures"] = self._recent_login_failures() + [time.time()]
        save_auth_state(state)

    def _clear_login_failures(self) -> None:
        state = load_auth_state()
        if state.get("login_failures"):
            state["login_failures"] = []
            save_auth_state(state)

    def _resolve_credentials(self) -> None:
        """자격 증명 우선순위: 인자 > 환경변수 > 저장된 자격 증명 > 직접 입력."""
        self.user_id = self.user_id or ""
        self.user_pw = self.user_pw or ""
        if not (self.user_id and self.user_pw):
            saved_id, saved_pw = load_saved_credentials(self.user_id)
            self.user_id = self.user_id or saved_id
            self.user_pw = self.user_pw or saved_pw
            if self.user_id and self.user_pw and self.verbose:
                print("저장된 KRX 자격 증명 사용(입력 생략)")
        if not (self.user_id and self.user_pw):
            print("KRX 데이터 조회에는 무료 KRX 계정 로그인이 필요합니다.")
            print("회원가입: https://data.krx.co.kr")
            if not self.user_id:
                self.user_id = input("KRX 아이디: ").strip()
            if not self.user_pw:
                self.user_pw = getpass.getpass("KRX 비밀번호: ")
            self._prompted = True

    def login(self) -> None:
        # 반복 재실행으로 인한 계정 잠금 방지: 최근 실패가 많으면 로그인 자체를 하지 않는다.
        fails = self._recent_login_failures()
        if len(fails) >= LOGIN_FAILURE_LIMIT:
            wait_min = max(1, int((LOGIN_FAILURE_WINDOW - (time.time() - fails[0])) // 60) + 1)
            raise AuthError(
                f"최근 {LOGIN_FAILURE_WINDOW // 60}분 내 로그인 실패가 "
                f"{len(fails)}회 기록되어 있습니다. 계정 잠금 방지를 위해 약 {wait_min}분 "
                "후 다시 실행하세요. (비밀번호를 바꿨다면 공식 사이트에서 로그인을 먼저 확인하세요.)"
            )

        self._resolve_credentials()

        # 로그인 시도는 한 번만 수행한다. 차단 응답이면 자동 재시도하지 않는다.
        self.session = requests.Session()
        try:
            warm = self.session.get(
                LOGIN_PAGE, headers={"User-Agent": USER_AGENT}, timeout=15
            )
            self._check_http_response(warm, "로그인 페이지")
            warm = self.session.get(
                LOGIN_JSP,
                headers={"User-Agent": USER_AGENT, "Referer": LOGIN_PAGE},
                timeout=15,
            )
            self._check_http_response(warm, "로그인 화면")
            payload = {
                "mbrNm": "", "telNo": "", "di": "", "certType": "",
                "mbrId": self.user_id, "pw": self.user_pw,
            }
            headers = {"User-Agent": USER_AGENT, "Referer": LOGIN_PAGE}
            resp = self.session.post(
                LOGIN_URL, data=payload, headers=headers, timeout=15
            )
        except requests.RequestException as exc:
            raise ConnectionError(f"KRX 로그인 통신 오류: {exc}") from exc

        self._check_http_response(resp, "로그인")
        data = response_json(resp, "로그인")
        code = data.get("_error_code", "")

        if code == "CD010":
            raise AuthError(
                "KRX 비밀번호 변경이 필요합니다. KRX 공식 사이트에서 변경 후 재시도하세요."
            )
        if code == "CD011":
            raise AuthError(
                "KRX 중복 로그인 응답이 발생했습니다. 기존 로그인 세션을 확인한 뒤 다시 실행하세요. "
                "자동 강제 로그인은 차단 위험을 줄이기 위해 수행하지 않습니다."
            )
        if code != "CD001":
            # 아이디/비밀번호 오류 등. 재실행 연쇄를 막기 위해 실패로 기록한다.
            self._record_login_failure()
            raise AuthError(
                f"KRX 로그인 실패 (error_code={code}): "
                f"{data.get('_error_message', '')}"
            )

        self._clear_login_failures()
        self._login_at = time.time()
        if self.verbose:
            print("KRX 로그인 성공")

        # 직접 입력한 자격 증명만 저장한다 (환경변수·이미 저장된 값은 다시 쓰지 않음).
        if self._prompted:
            if save_credentials(self.user_id, self.user_pw):
                print("KRX 자격 증명을 Windows 자격 증명 관리자에 저장했습니다. "
                      "다음 실행부터는 입력하지 않아도 됩니다. (삭제: --forget-auth)")
            else:
                print("keyring을 사용할 수 없어 자격 증명을 저장하지 않았습니다. "
                      "재입력을 피하려면 환경변수 KRX_ID / KRX_PW 를 설정하세요.")

    def _ensure_session(self) -> None:
        if time.time() - self._login_at > SESSION_TTL - 300:
            raise AuthError(
                "로그인 세션이 만료될 가능성이 있어 안전하게 중단합니다. "
                "저장된 월별 CSV는 유지됩니다. 다시 실행하면 미수집 월부터 이어집니다."
            )

    # ---------------- 업종분류현황 조회 ----------------
    def query_sector(self, trd_dd: str) -> list[dict]:
        """거래일 기준 KOSPI 업종분류현황 조회. 차단/인증 오류는 즉시 중단한다."""
        self._ensure_session()
        form = {
            "bld": BLD_SECTOR,
            "locale": "ko_KR",
            "trdDd": trd_dd,
            "mktId": MKT_ID,
            "share": "1",
            "money": "3",
            "csvxls_isNo": "false",
        }
        headers = {
            "User-Agent": USER_AGENT,
            "Referer": f"{BASE}/contents/MDC/MDI/outerLoader/index.cmd",
            "X-Requested-With": "XMLHttpRequest",
        }

        last_err: Exception | None = None
        for attempt in range(MAX_NETWORK_RETRIES + 1):
            self._wait_before_data_request()
            try:
                resp = self.session.post(
                    JSON_URL, headers=headers, data=form, timeout=25
                )
                self._check_http_response(resp, f"업종분류 조회({trd_dd})")

                # 로그인 만료/HTML 응답을 무한 재로그인하지 않고 종료한다.
                ctype = (resp.headers.get("Content-Type") or "").lower()
                # KRX는 정상 JSON도 content-type을 text/html로 보내므로 헤더가 아니라
                # 본문으로 판단한다: 로그아웃 문구가 있거나 HTML 태그로 시작할 때만 인증 오류.
                body_head = resp.text.lstrip()[:500]
                if "LOGOUT" in body_head or body_head.startswith("<"):
                    snippet = resp.text[:300].replace("\n", " ").replace("\r", " ")
                    since_login = int(time.time() - self._login_at)
                    raise AuthError(
                        f"{trd_dd} 조회에서 HTML 또는 로그아웃 응답을 받았습니다. "
                        f"(로그인 후 {since_login}초, status={resp.status_code}, "
                        f"content-type={ctype}, 본문={snippet!r}) "
                        "추가 로그인 요청 없이 중단합니다."
                    )

                data = response_json(resp, f"업종분류 조회({trd_dd})")
                return data.get("block1") or []

            except (BlockedError, AuthError, RuntimeError):
                raise
            except requests.RequestException as exc:
                last_err = exc
                if attempt >= MAX_NETWORK_RETRIES:
                    break
                wait = RETRY_BACKOFF_SECONDS[min(attempt, len(RETRY_BACKOFF_SECONDS) - 1)]
                print(
                    f"일시적 네트워크 오류({attempt + 1}/{MAX_NETWORK_RETRIES}): {exc}"
                )
                print(f"{wait}초 대기 후 재시도합니다.")
                time.sleep(wait)

        raise ConnectionError(f"KRX 조회 통신 실패({trd_dd}): {last_err}")


# ----------------------------------------------------------------------------
# 수집 로직
# ----------------------------------------------------------------------------
def month_end_dates(start_ym: str, end_ym: str) -> list[date]:
    """start_ym~end_ym(각 'YYYY-MM') 각 월의 말일 date 리스트."""
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(date(y, m, calendar.monthrange(y, m)[1]))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def keep_kospi_only(df: pd.DataFrame) -> pd.DataFrame:
    """시장구분 컬럼에서 코스피 종목만 남긴다.

    KRX가 코스피 외 종목(코스닥 등)을 섞어 돌려주는 경우에만 제외한다.
    시장구분 값이 예상 패턴과 전혀 다르면 모두 지우는 일이 없도록 그대로 반환한다.
    """
    if df.empty or "시장구분" not in df.columns:
        return df
    mask = df["시장구분"].astype(str).str.contains(KOSPI_MARKET_PATTERN)
    if mask.any() and not mask.all():
        dropped = int((~mask).sum())
        print(f"  코스피 외 종목 {dropped}건 제외: "
              f"{sorted(df.loc[~mask, '시장구분'].astype(str).unique())}")
        return df[mask].copy()
    return df


def rows_to_frame(rows: list[dict], trd_dd: str) -> pd.DataFrame:
    """raw rows → 정규화 DataFrame (코스피 종목만)."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    cols = {
        "ISU_SRT_CD": "종목코드",
        "ISU_ABBRV": "종목명",
        "MKT_TP_NM": "시장구분",
        "IDX_IND_NM": "업종명",
        "TDD_CLSPRC": "종가",
        "CMPPREVDD_PRC": "대비",
        "FLUC_RT": "등락률",
        "MKTCAP": "시가총액",
    }
    df = df[list(cols)].rename(columns=cols)
    for c in ["종가", "대비", "등락률", "시가총액"]:
        # 콤마 제거, 순수 '-'(결측)만 NaN 처리. 음수 부호(-1,500)는 유지.
        s = df[c].astype(str).str.replace(",", "", regex=False).str.strip()
        s = s.mask(s.isin(["-", ""]))
        df[c] = pd.to_numeric(s, errors="coerce")
    df["종목코드"] = df["종목코드"].astype(str).str.zfill(6)
    df.insert(0, "기준일자", f"{trd_dd[:4]}-{trd_dd[4:6]}-{trd_dd[6:]}")
    df.insert(1, "기준월", f"{trd_dd[:4]}-{trd_dd[4:6]}")
    return keep_kospi_only(df)


def has_market_data(rows: list[dict]) -> bool:
    """거래실적이 있는 날인지(휴일이면 빈 결과 또는 종가 전부 0/'-')."""
    if not rows:
        return False
    prices = [str(r.get("TDD_CLSPRC", "")).replace(",", "").strip()
              for r in rows]
    return any(p not in ("", "-", "0", "0.0") for p in prices)


def snapshot_month(client: KrxClient, month_end: date,
                   max_back: int = 12) -> pd.DataFrame | None:
    """월 말일부터 max_back 일까지 역보행하며 가장 가까운 거래일 스냅샷 반환."""
    today = date.today()
    anchor = min(month_end, today)  # 당월이면 오늘 기준
    for back in range(max_back + 1):
        d = anchor - timedelta(days=back)
        if d.weekday() >= 5:  # 토/일은 요청하지 않고 로컬에서 건너뜀
            continue
        rows = client.query_sector(d.strftime("%Y%m%d"))
        if has_market_data(rows):
            return rows_to_frame(rows, d.strftime("%Y%m%d"))
    return None


def collect(start_ym: str, end_ym: str, outdir: Path,
            sleep: float, force: bool, client: KrxClient) -> pd.DataFrame:
    monthly_dir = outdir / "monthly"
    monthly_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    month_ends = month_end_dates(start_ym, end_ym)
    total = len(month_ends)
    started = time.monotonic()
    empty_streak = 0
    print(f"수집 대상: KOSPI {start_ym} ~ {end_ym} ({total}개월)")
    print(f"데이터 조회 최소 간격: {client.request_interval:.1f}초")
    print("차단/인증 오류 발생 시 즉시 중단하며, 월별 CSV는 완료 즉시 저장합니다.")

    for i, me in enumerate(month_ends, 1):
        ym = f"{me.year}-{me.month:02d}"
        fpath = monthly_dir / f"{ym}.csv"

        if fpath.exists() and fpath.stat().st_size > 10 and not force:
            try:
                df = pd.read_csv(fpath, dtype={"종목코드": str})
                required = {"기준일자", "기준월", "종목코드", "업종명"}
                if required.issubset(df.columns) and not df.empty:
                    frames.append(df)
                    elapsed = time.monotonic() - started
                    print(f"[{i:>3}/{total}] {ym} : 캐시 사용({len(df)}종목) "
                          f"| 경과 {elapsed/60:.1f}분")
                    continue
                print(f"[{i:>3}/{total}] {ym} : 캐시 형식 오류 → 재수집")
            except Exception as exc:
                print(f"[{i:>3}/{total}] {ym} : 캐시 읽기 실패({exc}) → 재수집")

        df = snapshot_month(client, me)
        if df is None or df.empty:
            empty_streak += 1
            print(f"[{i:>3}/{total}] {ym} : 데이터 없음(건너뜀) "
                  f"| 연속 빈 결과 {empty_streak}/{MAX_CONSECUTIVE_EMPTY}")
            if empty_streak >= MAX_CONSECUTIVE_EMPTY:
                # 월말 12 평일 연속 빈 결과가 3개월 이면 사실상 휴일이 아님.
                # 차단 페이지 없이 빈 응답으로 제한하는 경우를 의심하고 멈춘다.
                raise BlockedError(
                    f"연속 {empty_streak}개월 빈 결과입니다. 휴일이 아닌 데도 데이터가 "
                    "반환되지 않아 빈 응답 형태의 요청 제한이 의심됩니다. "
                    "추가 요청 없이 중단합니다. 잠시 후 공식 사이트에서 접속 상태를 확인하세요."
                )
            if sleep > 0:
                time.sleep(sleep)
            continue
        empty_streak = 0

        temp_path = fpath.with_suffix(".csv.tmp")
        df.to_csv(temp_path, index=False, encoding="utf-8-sig")
        temp_path.replace(fpath)
        frames.append(df)

        elapsed = time.monotonic() - started
        remaining = (elapsed / i) * (total - i)
        print(
            f"[{i:>3}/{total}] {ym} : {df['기준일자'].iloc[0]} "
            f"{len(df)}종목 저장 | 경과 {elapsed/60:.1f}분 "
            f"| 예상 잔여 {remaining/60:.1f}분"
        )

        if sleep > 0:
            time.sleep(sleep)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_outputs(combined: pd.DataFrame, outdir: Path,
                  start_ym: str, end_ym: str) -> list[Path]:
    files = []
    combined = combined.sort_values(["기준일자", "종목코드"]).reset_index(drop=True)

    # 1) 통합 롱포맷
    main = outdir / f"KOSPI_sector_monthly_{start_ym}_{end_ym}.csv"
    combined.to_csv(main, index=False, encoding="utf-8-sig")
    files.append(main)

    # 2) 월 x 업종 종목수 요약
    pivot = combined.pivot_table(index="기준월", columns="업종명",
                                 values="종목코드", aggfunc="count", fill_value=0)
    summary = outdir / "KOSPI_sector_summary.csv"
    pivot.to_csv(summary, encoding="utf-8-sig")
    files.append(summary)
    return files


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def default_end_ym() -> str:
    """직전 완료 월(당월 데이터는 아직 확정되지 않으므로 기본 제외)."""
    today = date.today()
    y, m = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
    return f"{y}-{m:02d}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="KOSPI 구성종목 x 업종 월별 스냅샷 수집기 (KRX 정보데이터시스템)")
    ap.add_argument("--start", default="2015-01", help="시작 월 YYYY-MM (기본 2015-01)")
    ap.add_argument("--end", default=default_end_ym(),
                    help="종료 월 YYYY-MM (기본: 직전 완료 월)")
    ap.add_argument("--outdir", default="./kospi_sector_out",
                    help="출력 디렉터리 (기본 ./kospi_sector_out)")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="월별 추가 휴식 초 (기본 0, 데이터 요청 간격은 별도 적용)")
    ap.add_argument("--request-interval", type=float, default=15.0,
                    help="KRX 데이터 요청 사이 최소 대기 초 (기본 15, 최소 5)")
    ap.add_argument("--force", action="store_true",
                    help="캐시가 있어도 강제 재수집")
    ap.add_argument("--forget-auth", action="store_true",
                    help="저장된 KRX 자격 증명(자격 증명 관리자)을 삭제하고 종료")
    args = ap.parse_args()

    if args.forget_auth:
        forget_saved_credentials()
        return 0

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = KrxClient(request_interval=args.request_interval)

    try:
        client.login()
        combined = collect(args.start, args.end, outdir, args.sleep, args.force, client)
    except (BlockedError, AuthError, ConnectionError, RuntimeError) as exc:
        print(f"\n[안전 중단] {exc}")
        print("이미 저장된 monthly\\YYYY-MM.csv 파일은 유지됩니다.")
        print("문제 해결 후 같은 명령으로 다시 실행하면 기존 월은 건너뛰고 이어서 수집합니다.")
        return 2
    if combined.empty:
        print("수집된 데이터가 없습니다. 기간/계정을 확인하세요.")
        return 1

    files = build_outputs(combined, outdir, args.start, args.end)
    print("\n=== 완료 ===")
    print(f"총 {combined['기준월'].nunique()}개월, "
          f"{combined['종목코드'].nunique()}개 고유 종목, {len(combined)}행")
    for f in files:
        print(f"  - {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
