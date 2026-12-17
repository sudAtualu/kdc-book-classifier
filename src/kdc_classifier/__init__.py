"""KDC 대분류 자동 추천 모델.

제목·저자·출판사만으로 한국십진분류(KDC) 대분류(0~9)를 확률과 함께 예측하고,
확신도가 임계값 이상이면 자동 분류, 아니면 1·2위 후보를 붙여 사서 검토로 넘긴다.

    >>> from kdc_classifier import KDCClassifier
    >>> clf = KDCClassifier.load("outputs/kdc_model.joblib")
    >>> clf.predict("혼자 공부하는 파이썬", threshold=0.8)
"""

from .labels import KDC_NAMES, KDC_NAMES_EN
from .predict import KDCClassifier, Prediction

__all__ = ["KDCClassifier", "Prediction", "KDC_NAMES", "KDC_NAMES_EN"]
__version__ = "0.1.0"
