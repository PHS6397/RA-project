
from pathlib import Path
import pandas as pd

# ============================================================
# 1. 경로 설정
# ============================================================

INPUT_DIR = Path(
    r"C:\Users\user\Desktop\AI퀀트과정_교재\프로젝트 폴더\2차 프로젝트\kospi_sector_out\monthly"
)

# 기존 monthly 폴더와 분리하여 저장
OUTPUT_DIR = INPUT_DIR.parent / "monthly_bm"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. BM 산업 매핑 설정
# ============================================================

# 종목코드 : (종목명, 변경할 BM 업종)
SECTOR_MAPPING = {

    # 음식료·담배
    "033780": ("KT&G", "음식료·담배"),

    # 섬유·의류
    "241590": ("화승엔터프라이즈", "섬유·의류"),
    "194370": ("제이에스코퍼레이션", "섬유·의류"),
    "002170": ("삼양통상", "섬유·의류"),
    "004700": ("조광피혁", "섬유·의류"),
    "011330": ("유니켐", "섬유·의류"),
    "111380": ("동인기연", "섬유·의류"),

    # 오락·문화 (조건부 연결)
    "084680": ("이월드", "오락·문화"),
    "037270": ("YG PLUS", "오락·문화"),
}

SOURCE_SECTOR = "기타제조"


# ============================================================
# 3. CSV 읽기
# ============================================================

def read_csv_auto(path):

    encodings = ["utf-8-sig", "cp949", "euc-kr"]

    for encoding in encodings:
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                dtype={"종목코드": str}
            )
        except UnicodeDecodeError:
            continue

    raise ValueError(f"CSV 인코딩 오류: {path}")


# ============================================================
# 4. 업종명 변경
# ============================================================

def convert_sector(df):

    df = df.copy()

    df["종목코드"] = (
        df["종목코드"]
        .astype(str)
        .str.strip()
        .str.zfill(6)
    )

    df["업종명"] = df["업종명"].astype(str).str.strip()

    changed_records = []

    for code, (stock_name, target_sector) in SECTOR_MAPPING.items():

        mask = (
            (df["종목코드"] == code)
            & (df["업종명"] == SOURCE_SECTOR)
        )

        count = int(mask.sum())

        if count > 0:

            df.loc[mask, "업종명"] = target_sector

            changed_records.append({
                "종목코드": code,
                "종목명": stock_name,
                "기존업종": SOURCE_SECTOR,
                "변경업종": target_sector,
                "변경건수": count
            })

    return df, changed_records


# ============================================================
# 5. 월별 CSV 전체 처리
# ============================================================

def main():

    csv_files = sorted(INPUT_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"월별 CSV가 없습니다: {INPUT_DIR}"
        )

    print("=" * 60)
    print("KOSPI 월별 산업분류 → BM 산업분류 변환")
    print("=" * 60)

    total_changed = 0
    all_logs = []

    for file in csv_files:

        df = read_csv_auto(file)

        required_columns = ["종목코드", "종목명", "업종명"]

        if not all(col in df.columns for col in required_columns):
            print(f"[제외] 필수 컬럼 부족: {file.name}")
            continue

        converted_df, logs = convert_sector(df)

        # 수정된 월별 파일 저장
        output_path = OUTPUT_DIR / file.name

        converted_df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        changed_count = sum(
            item["변경건수"] for item in logs
        )

        total_changed += changed_count

        for item in logs:
            item["기준월"] = file.stem
            all_logs.append(item)

        print(
            f"[완료] {file.stem} | "
            f"변경 종목 행 수: {changed_count}"
        )

    # ========================================================
    # 6. 변경 내역 저장
    # ========================================================

    if all_logs:

        log_df = pd.DataFrame(all_logs)

        log_df = log_df[
            [
                "기준월",
                "종목코드",
                "종목명",
                "기존업종",
                "변경업종",
                "변경건수"
            ]
        ]

        log_df.to_csv(
            OUTPUT_DIR / "BM_산업분류_변경내역.csv",
            index=False,
            encoding="utf-8-sig"
        )

    else:

        log_df = pd.DataFrame()

    # ========================================================
    # 7. 결과 확인
    # ========================================================

    print("\n" + "=" * 60)
    print("산업분류 변환 완료")
    print("=" * 60)

    print(f"처리 월별 파일: {len(csv_files)}개")
    print(f"총 변경 행 수: {total_changed}건")

    print("\n종목별 변경 내역:")

    if not log_df.empty:

        summary = (
            log_df.groupby(
                ["종목명", "기존업종", "변경업종"]
            )["변경건수"]
            .sum()
            .reset_index()
        )

        print(summary.to_string(index=False))

    print("\n저장 위치:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
