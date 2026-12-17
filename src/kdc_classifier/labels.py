"""KDC 대분류 이름."""

KDC_NAMES = {0: "총류", 1: "철학", 2: "종교", 3: "사회과학", 4: "자연과학",
             5: "기술과학", 6: "예술", 7: "언어", 8: "문학", 9: "역사"}

# 그래프용 영문 라벨 (기본 글꼴에서 한글이 깨지는 환경 대비)
KDC_NAMES_EN = {0: "General", 1: "Philosophy", 2: "Religion", 3: "SocialSci",
                4: "NaturalSci", 5: "Technology", 6: "Arts", 7: "Language",
                8: "Literature", 9: "History"}


def label_text(code: int) -> str:
    """3 → '3 사회과학'"""
    return f"{code} {KDC_NAMES[int(code)]}"
