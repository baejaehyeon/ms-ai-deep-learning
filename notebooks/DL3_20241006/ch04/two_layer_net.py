# coding: utf-8
# coding: utf-8
import sys, os
current_dir = os.path.dirname(__file__)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import numpy as np
from common.layers import *
from common.gradient import numerical_gradient
from collections import OrderedDict

# 입력 → 숨김층 → 출력으로 이어지는 신경망(2개의 층)
# 실무에서는 개발할 땐 역전파 구현이 맞는지 수치미분으로 한 번 확인하고, 이후엔 역전파만 사용한다.
class TwoLayerNet:

    # 가중치 초기화
    # 모두 0이면 학습이 제대로 안 돼서 랜덤한 작은 값으로 시작
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params = {}

        # 입력층 -> 숨김층의 가중치와 편향
        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)

        # 숨김층 -> 출력층의 가중치와 편향
        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

        # 계층 생성
        self.layers = OrderedDict()
        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['Relu1'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])

        self.lastLayer = SoftmaxWithLoss()

    # 예측
    def predict(self, x):
        for layer in self.layers.values() :
            x = layer.forward(x)
        return x

    # 손실을 구하는 함수(예측 결과 실패)
    # x : 입력 데이터, y : 예측 데이터, t : 정답 데이터
    def loss(self, x, t):
        y = self.predict(x)
        return self.lastLayer.forward(y, t)

    # 정확도를 구하는 함수(예측 결과 성공)
    # x : 입력 데이터, y : 예측 데이터, t : 정답 데이터
    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        if t.ndim != 1 : t = np.argmax(t, axis=1)

        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    # 기울기를 구하는 함수
    # 각 파라미터(가중치, 편향)를 아주 조금씩 변화시켜서 오차가 어떻게 변하는지 측정해 기울기를 구함
    def numerical_gradient(self, x, t):
        loss_W = lambda W: self.loss(x, t)

        grads = {}
        grads['W1'] = numerical_gradient(loss_W, self.params['W1'])
        grads['b1'] = numerical_gradient(loss_W, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_W, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_W, self.params['b2'])

        return grads
    
    # 역전파를 활용한 경사하강법
    # 위 numerical_gradient를 이용해 기울기를 구한 뒤, 하강시킴.
    def gradient(self, x, t):
        # forward
        self.loss(x, t)

        # backward
        dout = 1
        dout = self.lastLayer.backward(dout)

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers : 
            dout = layer.backward(dout)

        # 결과 저장
        grads = {}
        grads['W1'], grads['b1'] = self.layers['Affine1'].dW, self.layers['Affine1'].db
        grads['W2'], grads['b2'] = self.layers['Affine2'].dW, self.layers['Affine2'].db

        
        return grads
    
