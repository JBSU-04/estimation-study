import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0) # 난수 생성기 (0: 매번 같은 결과)
mean = [0, 0] 
P = [[5, 4], [4, 5]]  # 공분산 행렬
points = rng.multivariate_normal(mean, P, size=1000) # 1000개의 샘플 생성(난수생성) 
print(points[:3]) # 샘플 앞의 3개 출력

m = points.mean(axis=0) # 평균 계산
C = np.cov(points[:, 0], points[:, 1]) # 공분산 계산
print("평균:", m) # 평균 출력
print("공분산:", C) # 공분산 출력

lam, V = np.linalg.eig(C) # 고유값과 고유벡터 계산
k = np.sqrt(-2 * np.log(1-0.95)) # 95% 신뢰구간을 위한 스케일링 인자 계산(카이제곱 분포의 2차원 신뢰구간)
print("고유값:", lam) # 고유값 출력
print("반축 길이:", k * np.sqrt(lam)) # 반축 길이 출력

t = np.linspace(0, 2 * np.pi, 200) # 0~2π 범위의 100개의 점 생성
y1 = k * np.sqrt(lam[0]) * np.cos(t) # 첫 번째 반축에 대한 타원 좌표 계산
y2 = k * np.sqrt(lam[1]) * np.sin(t) # 두 번째 반축에 대한 타원 좌표 계산
x = m[0] + V[0, 0] * y1 + V[0, 1] * y2 
# 타원의 x 좌표 계산 (m[0]은 평균의 x 좌표, V[0, 0]과 V[0, 1]은 고유벡터의 x 성분)
y = m[1] + V[1, 0] * y1 + V[1, 1] * y2 
# 타원의 y 좌표 계산 (m[1]은 평균의 y 좌표, V[1, 0]과 V[1, 1]은 고유벡터의 y 성분)
# 결론적으로 타원의 중심이 평균 m에 위치하고 x, y 좌표는 
# 고유벡터의 방향(즉 장축, 단축축 방향)으로 스케일링된(사영된) 좌표를 나타냄

plt.scatter(points[:, 0], points[:, 1], s=1) # 샘플 점들을 산점도로 그림
plt.plot(x, y, color='blue') # 타원을 파란색으로 그림
plt.axis('equal') # x축과 y축의 비율을 동일하게 설정
plt.savefig("result.png") # 결과를 result.png 파일로 저장

# 검증
e = points - m
z1 = e @ V[:, 0]
z2 = e @ V[:, 1]
d2 = z1**2 / lam[0] + z2**2 / lam[1]
print("타원 안 비율:", np.mean(d2 <= k**2))
plt.show()