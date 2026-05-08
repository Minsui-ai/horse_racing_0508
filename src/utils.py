import os
import matplotlib.pyplot as plt
import koreanize_matplotlib
import logging

def setup_font():
    """Matplotlib 한글 폰트 설정 (koreanize-matplotlib 사용)"""
    # 기본적으로 import 만으로 설정되지만, 추가 설정이 필요할 경우 여기서 처리
    plt.rcParams['axes.unicode_minus'] = False

def get_logger(name):
    """표준 로거 생성"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

def save_image(fig, filename):
    """시각화 이미지를 images 폴더에 저장"""
    os.makedirs('images', exist_ok=True)
    filepath = os.path.join('images', filename)
    fig.savefig(filepath, bbox_inches='tight')
    return filepath
