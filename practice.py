import numpy as np
import matplotlib.pylab as plt

# # def AND(x1, x2):
# #     w1, w2, theta = 0.5, 0.5, 0.7
# #     tmp = x1 * w1 + x2 * w2
# #     if tmp <= theta:
# #         return 0
# #     elif tmp > theta:
# #         return 1

# # print(AND(0, 0)) # 0을 출력
# # print(AND(1, 0)) # 0을 출력
# # print(AND(0, 1)) # 0을 출력
# # print(AND(1, 1)) # 1을 출력


# x = np.array([0, 1])
# w = np.array([0.5, 0.5])
# b = -0.7

# print(w*x)
# print(np.sum(w*x))
# print(np.sum(w*x) + b)

def AND(x1, x2):
    x = np.array([x1, x2])
    w = np.array([0.5, 0.5])
    b = -0.7
    tmp = np.sum(w*x) + b
    if tmp <= 0:
        return 0
    else:
        return 1


def NAND(x1, x2):
    x = np.array([x1, x2])
    w = np.array([-0.5, -0.5])
    b = 0.7    
    tmp = np.sum(w*x)+b
    if tmp <= 0: return 0
    else: return 1

def OR(x1, x2):
    x = np.array([x1, x2])
    w = np.array([0.5, 0.5])
    b = -0.2
    tmp = np.sum(w*x) + b
    if tmp <= 0: return 0
    else: return 1

def XOR(x1, x2):
    s1 = NAND(x1, x2) # 1,1 거르기
    s2 = OR(x1, x2)   # 0,0 거르기
    y = AND(s1, s2)
    return y

# print(XOR(0,0)) # 0
# print(XOR(1,0)) # 1
# print(XOR(0,1)) # 1
# print(XOR(1,1)) # 0

# 계단 함수 (부동소수점(실수)만 처리 가능함. numpy배열 처리 불가)
# 입력이 0을 넘으면 1 출력, 0 이하면 0 출력
# def step_function(x):
#     if x > 0 : return 1
#     else: return 0

# 계단 함수(numpy 배열도 처리 가능함)
# 입력이 0을 넘으면 1 출력, 0 이하면 0 출력
def step_function(x):
    y = x > 0
    return y.astype(int) # y의 type을 bool형에서 int형으로 형 변환
    # astype()은 numpy 배열의 자료형을 변환하는 함수

# x = np.array([-1.0, 1.0, 2.0])
# print(x)

# y = x >0
# print(y)

def step_function(x):
    return np.array(x>0, dtype=int)

# -5.0부터 5.0 전까지 0.1 간격의 numpy 배열 생성 ([-5.0, -4.9, ... 4.9])
# x = np.arange(-5.0, 5.0, 0.1) 
# y = step_function(x)

# plt.plot(x,y)
# plt.ylim(-0.1, 1.1)
# plt.show()


def sigmoid(x):
    return 1/(1+np.exp(-x))

# x = np.array([-1.0, 1.0, 2.0])
# print(sigmoid(x))

# t = np.array([1.0, 2.0, 3.0])
# print(1.0 + t)
# print(1.0 / t)

# x = np.arange(-5.0, 5.0, 0.1)
# y = sigmoid(x) # sigmoid 함수로 변경

# plt.plot(x, y)
# plt.ylim(-0.1, 1.1) # y축 범위 지정
# plt.show()


def relu(x):
    return np.maximum(0,x)

# A = np.array([1,2,3,4])
# print(A)
# print(np.ndim(A)) # 배열의 차원 수
# print(A.shape)    # 배열의 형상 (열,행 출력)
# print(A.shape[0])

# B = np.array([[1,2], [3,4], [5,6]])
# print(B)
# print(np.ndim(B))
# print(B.shape)



# A = np.array([[1,2],[3,4]])
# print(A.shape)

# B = np.array([[5,6],[7,8]])
# print(B.shape)

# 행렬의 곱 np.dot
# 출력 값 : ([[1x5 + 2x7 , 1×6 + 2×8], [3x5 + 4x7, 3x6 + 4x8]]) = ([[19, 22], [43, 50]])
# print(np.dot(A,B)) 
# print(np.dot(B,A))

# A = np.array([[1,2,3], [4,5,6]])
# B = np.array([[1,2], [3,4], [5,6]])
# print(A.shape)
# print(B.shape)

# print(np.dot(A,B))
# print(np.dot(B,A))

# C = np.array([[1,2], [3,4]])
# print(C.shape)
# print(np.dot(A, C))

# A = np.array([[1,2],[3,4],[5,6]])
# B = np.array([7,8])
# print(A.shape)
# print(B.shape)

# print(np.dot(A,B))

# X = np.array([1,2])
# W = np.array([[1,3,5], [2,4,6]])
# print(X.shape)
# print(W.shape)

# print(np.dot(X,W))

# X = np.array([1.0, 0.5])
# W1 = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
# B1 = np.array([0.1, 0.2, 0.3])

# print(W1.shape)
# print(X.shape)
# print(B1.shape)

# A1 = np.dot(X,W1) + B1
# print(A1)

# Z1 = sigmoid(A1)
# print(Z1)

# W2 = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
# B2 = np.array([0.1, 0.2])

# print(Z1.shape)
# print(W2.shape)
# print(B2.shape)

# A2 = np.dot(Z1, W2) + B2
# Z2 = sigmoid(A2)
# print(A2)
# print(Z2)

def identity_function(x):
    return x

# W3 = np.array([[0.1, 0.3], [0.2, 0.4]])
# B3 = np.array([0.1, 0.2])

# A3 = np.dot(Z2, W3) + B3
# Y = identity_function(A3)
# print(Y)

# 가중치와 편향 초기화 후 딕셔너리 변수인 network에 저장
def init_network():
    network = {}
    network['W1'] = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    network['b1'] = np.array([0.1, 0.2, 0.3])
    network['W2'] = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
    network['b2'] = np.array([0.1, 0.2])
    network['W3'] = np.array([[0.1, 0.3], [0.2, 0.4]])
    network['b3'] = np.array([0.1, 0.2])
    
    return network

# 입력 신호를 출력으로 변환
def forward(network, x):
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, W1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, W3) + b3
    y = identity_function(a3)
    
    return y

# network = init_network()
# x = np.array([1.0, 0.5])
# y = forward(network, x)
# print(y)

# a = np.array([0.3, 2.9, 4.0])

# exp_a = np.exp(a)
# print(exp_a)

# sum_exp_a = np.sum(exp_a)
# print(sum_exp_a)

# y  = exp_a / sum_exp_a
# print(y)

# def softmax(a):
#     exp_a = np.exp(a)
#     sum_exp_a = np.sum(exp_a)
#     y = exp_a / sum_exp_a
    
#     return y

# print(softmax(a))

# a = np.array([1010, 1000, 990])
# print(np.exp(a) / np.sum(np.exp(a)))

# c = np.max(a)
# print(a-c)

# print(np.exp(a-c) / np.sum(np.exp(a-c)))

# def softmax(a):
#     c = np.max(a)
#     exp_a = np.exp(a-c)
#     sum_exp_a = np.sum(exp_a)
#     y = exp_a / sum_exp_a

#     return y

def softmax(a):
    c = np.max(a, axis=-1, keepdims=True)
    exp_a = np.exp(a - c)
    return exp_a / np.sum(exp_a, axis=-1, keepdims=True)

# print(softmax(a))

# a = np.array([0.3, 2.9, 4.0])
# y = softmax(a)
# print(y)
# print(np.sum(y))

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import pickle
from collections import OrderedDict
from dataset.mnist import load_mnist

# (x_train, t_train), (x_test, t_test) = \
#     load_mnist(flatten = True, normalize = False)

# print(x_train.shape)  # (60000, 784)
# print(t_train.shape)  # (60000,)
# print(x_test.shape)   # (10000, 784)
# print(t_test.shape)   # (10000,)

from PIL import Image

def img_show(img):
    pil_img = Image.fromarray(np.uint8(img))
    pil_img.show()

# img = x_train[0]
# label = t_train[0]
# print(label)

# print(img.shape)
# img = img.reshape(28, 28)
# print(img.shape)

# img_show(img)  # 실행할 때마다 사진 앱이 열려서 주석 처리


def get_data():
    (x_train, t_train), (x_test, t_test) = \
        load_mnist(normalize = True, flatten = True, one_hot_label = False)

    return x_test, t_test

def init_network():
    with open(os.path.dirname(__file__) + "/sample_weight.pkl", 'rb') as f:
        network = pickle.load(f)
    return network

def predict(network, x):
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 =np.dot(x, W1) + b1
    z1 = sigmoid(a1)
    a2 =np.dot(z1, W2) + b2
    z2 = sigmoid(a2)
    a3 =np.dot(z2, W3) + b3
    y = softmax(a3)

    return y

# x, t = get_data()
# network = init_network()

# accuracy_cnt = 0

# for i in range(len(x)):
#     y = predict(network, x[i])
#     p = np.argmax(y)
#     if p == t[i]:
#         accuracy_cnt += 1

# print("Accuracy:" + str(float(accuracy_cnt) / len(x)))

# x, _  = get_data()
# network = init_network()
# W1, W2, W3 = network['W1'], network['W2'], network['W3']

# print(x.shape)
# print(x[0].shape)
# print(W1.shape)
# print(W2.shape)
# print(W3.shape)

# x, t = get_data()
# network = init_network()

# batch_size = 100
# accuracy_cnt = 0

# for i in range(0, len(x), batch_size):
#     x_batch = x[i:i+batch_size]
#     y_batch = predict(network, x_batch)
#     p = np.argmax(y_batch, axis = 1)
#     accuracy_cnt += np.sum(p == t[i:i+batch_size])

# print("Accuracy :" + str(float(accuracy_cnt) / len(x)))

# print(list(range(0,10)))
# print(list(range(0,10,3)))

# x = np.array([[0.1, 0.8, 0.1], [0.3, 0.1, 0.6], [0.2, 0.5, 0.3], [0.8, 0.1, 0.1]])
# y = np.argmax(x, axis = 1)

# print(y)

# y = np.array([1,2,1,0])
# t = np.array([1,2,0,0])

# print(y==t)
# print(np.sum(y==t))

def sum_squares_error(y, t):
    return 0.5 * np.sum((y-t)**2)

# t = [0,0,1,0,0,0,0,0,0,0]
# y = [0.1, 0.05, 0.6, 0.0, 0.05, 0.1, 0.0, 0.1, 0.0, 0.0]

# 신경망의 답이 정답에서 얼마나 떨어져 있는지를 나타내는 거리를 의미함
# 전체를 (y-t)**2 한 것의 합 / 2
# print(sum_squares_error(np.array(y), np.array(t)))

# y = [0.1, 0.05, 0.1, 0.0, 0.05, 0.1, 0.0, 0.6, 0.0, 0.0]
# 전체를 (y-t)**2 한 것의 합 / 2
# print(sum_squares_error(np.array(y), np.array(t)))

def cross_entropy_error(y, t):
    delta = 1e-7
    return -np.sum(t * np.log(y + delta))

# t = [0,0,1,0,0,0,0,0,0,0]
# y = [0.1, 0.05, 0.6, 0.0, 0.05, 0.1, 0.0, 0.1, 0.0, 0.0]

# print(cross_entropy_error(np.array(y), np.array(t)))

# y = [0.1, 0.05, 0.1, 0.0, 0.05, 0.1, 0.0, 0.5, 0.0, 0.0]
# print(cross_entropy_error(np.array(y), np.array(t)))


(x_train, t_train), (x_test, t_test) = \
    load_mnist(normalize = True, one_hot_label = True)

# print(x_train.shape)
# print(t_train.shape)

train_size = x_train.shape[0]
batch_size = 10

batch_mask = np.random.choice(train_size, batch_size)
x_batch = x_train[batch_mask]
t_batch = t_train[batch_mask]

# 0 이상 60,000 미만 숫자 10개 랜덤으로 가져옴
# print(np.random.choice(60000,10))

def cross_entropy_error(y, t):
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    if t.size == y.size:
        t = t.argmax(axis=1)

    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size


# 수치 미분의 나쁜 구현의 예
# def numerical_diff(f, x):
#     h = 1e-50
#     return (f(x+h) - f(x)) / h

# 수치 미분의 좋은 예
def numerical_diff(f, x):
    h = 1e-4 #0.0001
    return(f(x+h) - f(x-h))/ (2 * h)

def function_1(x):
    return 0.01*x**2 + 0.1*x

# x = np.arange(0.0, 20.0, 0.1) # 0~20까지 0.1 간격의 배열 x를 만듦(20은 미포함)
# y = function_1(x)
# plt.xlabel("x")
# plt.ylabel("f(x)")
# plt.plot(x, y)
# plt.show()

# print(numerical_diff(function_1, 5))
# print(numerical_diff(function_1, 10))

# 편미분
def function_2(x):
    return x[0]**2+x[1]**2
    # 또는 return np.sum(x**2)

# x0 = 3, x1 = 4일때, x0에 대한 편미분을 구해라
def function_tmp1(x0):
    return x0*x0 + 4.0 ** 2.0

# print(numerical_diff(function_tmp1, 3.0))


# x0 = 3, x1 = 4일때, x1에 대한 편미분을 구해라
def function_tmp2(x1):
    return 3.0**2.0 + x1 * x1

# print(numerical_diff(function_tmp2, 4.0))

# 기울기 구하는 함수
# def numerical_gradient(f, x):
#     h = 1e-4 #0.0001
#     grad = np.zeros_like(x) # x와 형상이 같은 배열 생성

#     for idx in range(x.size): 
#         tmp_val = x[idx]

#         #f(x+h) 계산
#         x[idx] = tmp_val +h
#         fxh1= f(x)

#         # f(x-h) 계산
#         x[idx] = tmp_val - h
#         fxh2 = f(x)

#         grad[idx] = (fxh1 - fxh2) / (2 * h)
#         x[idx] = tmp_val    # 값 복원

#     return grad

def numerical_gradient(f, x):
    h = 1e-4
    grad = np.zeros_like(x)

    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index      # (0,0), (0,1), ... 칸 위치
        tmp_val = x[idx]

        x[idx] = tmp_val + h
        fxh1 = f(x)

        x[idx] = tmp_val - h
        fxh2 = f(x)

        grad[idx] = (fxh1 - fxh2) / (2 * h)
        x[idx] = tmp_val
        it.iternext()

    return grad


# print(numerical_gradient(function_2, np.array([3.0, 4.0])))
# print(numerical_gradient(function_2, np.array([0.0, 2.0])))
# print(numerical_gradient(function_2, np.array([3.0, 0.0])))

# f : 최적화하려는 함수 , init_x: 초기값, lr : learning rate(학습률), step_num : 경사법에 따른 반복 횟수
def gradient_descent(f, init_x, lr=0.01, step_num = 100):
    x = init_x

    for i in range(step_num):
        grad = numerical_gradient(f, x)
        x-= lr * grad
    
    return x

def function_2(x):
    return x[0]**2 + x[1]**2

# init_x = np.array([-3.0, 4.0])
# print(gradient_descent(function_2, init_x = init_x, lr=0.1, step_num=100))

# # 학습률이 너무 클 때
# init_x = np.array([-3.0, 4.0])
# print(gradient_descent(function_2, init_x = init_x, lr=10.0, step_num=100))

# # 학습률이 너무 작을 때
# init_x = np.array([-3.0, 4.0])
# print(gradient_descent(function_2, init_x = init_x, lr=1e-10, step_num=100))

class simpleNet:
    def __init__(self):
        self.W = np.random.randn(2,3)

    def predict(self, x):
        return np.dot(x, self.W)
    
    def loss(self, x, t):
        z = self.predict(x)
        y = softmax(z)
        loss = cross_entropy_error(y, t)
        
        return loss

net = simpleNet()
# 가중치 매개변수
# print(net.W)

x = np.array([0.6, 0.9])
p = net.predict(x) # 각 클래스 점수 (softmax 전). 최댓값 인덱스는 np.argmax(p)
# print(p)

# print(np.argmax(p))
t = np.array([0, 0, 1])
# print(net.loss(x, t))

def f(W):
    return net.loss(x, t)

dW = numerical_gradient(f, net.W)
# print(dW)

f = lambda W: net.loss(x, t)
dW = numerical_gradient(f, net.W)

class TwoLayerNet:
    def __init__(self, input_size, hidden_size, output_size, weight_init_std = 0.01):

        # 가중치 초기화
        self.params = {}
        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

    def predict(self, x):
        W1, W2 = self.params['W1'], self.params['W2']
        b1, b2 = self.params['b1'], self.params['b2']

        a1 = np.dot(x, W1) + b1
        z1 =  sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        z2 = softmax(a2)

        return z2
    
    # x : 입력 데이터, t : 정답 레이블
    def loss(self, x, t):
        y = self.predict(x)

        return cross_entropy_error(y, t)
    
    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis = 1)
        t = np.argmax(t, axis = 1)

        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    def numerical_gradient(self, x, t):
        loss_W = lambda W: self.loss(x, t)

        grads = {}
        grads['W1'] = numerical_gradient(loss_W, self.params['W1'])
        grads['b1'] = numerical_gradient(loss_W, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_W, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_W, self.params['b2'])

        return grads


net = TwoLayerNet(input_size = 784, hidden_size = 100, output_size = 10)
net.params['W1'].shape # (784, 100)
net.params['b1'].shape # (100, )
net.params['W2'].shape # (100, 10)
net.params['b2'].shape # (10, )

# x = np.random.rand(100, 784)
# y = net.predict(x)

# x = np.random.rand(100, 784)    # 더미 입력 데이터
# t = np.random.rand(100, 10)     # 더미 정답 레이블

# grads = net.numerical_gradient(x, t)    # 기울기 계산

# grads['W1'].shape   # (784, 100)
# grads['b1'].shape   # (100, )
# grads['W2'].shape   # (100, 10)
# grads['b2'].shape   # (10, )


# 미니배치 학습 구현
# (x_train, t_train), (x_test, t_test) = \
#     load_mnist(normalize = True, one_hot_label = True)

# train_loss_list = []

# # 하이퍼 파라미터
# iters_num = 10000
# train_size = x_train.shape[0]
# batch_size = 100   # 미니배치 크기
# learning_rate = 0.1
# network = TwoLayerNet(input_size = 784, hidden_size = 50, output_size = 10)

# for i in range(iters_num):
#     # 미니배치 획득
#     batch_mask = np.random.choice(train_size, batch_size)
#     x_batch = x_train[batch_mask]
#     t_batch = t_train[batch_mask]

#     # 기울기 계산
#     grad = network.numerical_gradient(x_batch, t_batch)
#     # grad = network.gradient(x_batch, t_batch) # 성능개선판

#     # 매개변수 갱신
#     for key in ('W1', 'b1', 'W2', 'b2'):
#         network.params[key] -= learning_rate * grad[key]

#     # 학습 경과 기록
#     loss = network.loss(x_batch, t_batch)
#     train_loss_list.append(loss)
#     print(i, loss)



# # 시험 데이터로 평가하기
# (x_train, t_train), (x_test, t_test) = \
#     load_mnist(normalize = True, one_hot_label = True)

# network = TwoLayerNet(input_size = 784, hidden_size = 50, output_size = 10)

# # 하이퍼 파라미터
# iters_num = 10000 # 반복 횟수 
# train_size = x_train.shape[0]
# batch_size = 100   # 미니배치 크기
# learning_rate = 0.1

# train_loss_list = []
# train_acc_list = []
# test_acc_list = []

# # 1에포크당 반복 수
# iter_per_epoch = max(train_size / batch_size, 1)

# for i in range(iters_num):
#     # 미니배치 획득
#     batch_mask = np.random.choice(train_size, batch_size)
#     x_batch = x_train[batch_mask]
#     t_batch = t_train[batch_mask]

#     # 기울기 계산
#     grad = network.numerical_gradient(x_batch, t_batch)
#     #grad = network.gradient(x_batch, t_batch) # 성능개선판

#     # 매개변수 갱신
#     for key in ('W1', 'b1', 'W2','b2'):
#         network.params[key] -= learning_rate * grad[key]

#     # 학습 경과 기록
#     loss = network.loss(x_batch, t_batch)
#     train_loss_list.append(loss)

#     # 1에포크당 정확도 계산
#     if i % iter_per_epoch == 0:
#         train_acc = network.accuracy(x_train, t_train)
#         test_acc = network.accuracy(x_test, t_test)
#         train_acc_list.append(train_acc)
#         test_acc_list.append(test_acc)
#         print("train acc, test acc |" + str(train_acc) + ", " + str(test_acc))



class MulLayer:
    def __init__(self):
        self.x = None
        self.y = None

    def forward(self, x, y):
        self.x = x
        self.y = y
        out = x * y

        return out
    
    def backward(self, dout):
        dx = dout * self.y      # x,y 바꾸기
        dy = dout * self.x

        return dx, dy

apple = 100
apple_num = 2
tax = 1.1

# 계층들
mul_apple_layer = MulLayer()
mul_tax_layer = MulLayer()

# 순전파
apple_price = mul_apple_layer.forward(apple, apple_num)
price = mul_tax_layer.forward(apple_price, tax)

# print(price)

# 미분(역전파)
dprice = 1
dapple_price, dtax = mul_tax_layer.backward(dprice)
dapple, dapple_num = mul_apple_layer.backward(dapple_price)

# print(dapple, dapple_num, dtax) 

# 덧셈 계층
class AddLayer:
    def __init__(self):
        pass
    
    def forward(self, x, y):
        out = x + y
        
        return out
    
    def backward(self, dout):
        dx = dout * 1
        dy = dout * 1

        return dx, dy
    
apple = 100
apple_num = 2
orange = 150
orange_num = 3
tax = 1.1

# 계층들
mul_apple_layer= MulLayer()
mul_orange_layer = MulLayer()
add_apple_orange_layer = AddLayer()
mul_tax_layer = MulLayer()

# 순전파
apple_price = mul_apple_layer.forward(apple, apple_num)
orange_price = mul_orange_layer.forward(orange, orange_num)
all_price = add_apple_orange_layer.forward(apple_price, orange_price)
price = mul_tax_layer.forward(all_price, tax)

# 역전파
dprice = 1
dall_price, dtax = mul_tax_layer.backward(dprice)
dapple_price, dorange_price = add_apple_orange_layer.backward(dall_price)
dorange, dorange_num = mul_orange_layer.backward(dorange_price)
dapple, dapple_num = mul_apple_layer.backward(dapple_price)

# print(price)
# print(dapple_num, dapple, dorange, dorange_num, dtax)


class Relu:
    def __init__(self):
        self.mask = None
    
    def forward(self, x):
        # 0 이하인 칸을 True로 
        self.mask = (x<= 0)
        out = x.copy()
        # True 인 칸(0 이하인 칸)을 0으로 바꿈
        out[self.mask] = 0

        return out
    
    def backward(self, dout):
        # forward때 막혔던 칸(0 이하였던 칸)의 기울기를 0으로 만듦
        dout[self.mask] = 0
        dx = dout

        return dx

x = np.array([[1.0, -0.5], [-2.0, 3.0]])
# print(x)

mask = (x <= 0)
# print(mask)


class Sigmoid:
    def __init__(self):
        self.out = None

    def forward(self, x):
        out = 1 / (1 + np.exp(-x))
        self.out = out

        return out
    
    def backward(self, dout):
        dx = dout * (1.0 - self.out) * self.out

        return dx

# X = np.random.rand(2)
# W = np.random.rand(2,3)
# B = np.random.rand(3)

# print(X.shape)
# print(W.shape)
# print(B.shape)

# Y = np.dot(X, W) + B

# X_dot_W = np.array([[0,0,0], [10,10,10]])
# B = np.array([1,2,3])

# print(X_dot_W)
# print(X_dot_W + B)

# dY = np.array([[1,2,3], [4,5,6]])
# print(dY)
# dB = np.sum(dY, axis = 0)
# print(dB)

class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        out = np.dot(x, self.W) + self.b

        return out
    
    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis = 0)

        return dx

class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None    # 손실함수
        self.y = None       # softmax의 출력
        self.t = None       # 정답 레이블(원-핫 벡터)

    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_error(self.y, self.t)

        return self.loss

    def backward(self, dout = 1):
        batch_size = self.t.shape[0]
        dx = (self.y - self.t) / batch_size

        return dx

# 오차역전파법을 적용한 신경망 구현
class TwoLayerNet:
    def __init__(self, input_size, hidden_size, output_size, weight_init_std = 0.01):
        # 가중치 초기화
        self.params = {}
        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

        # 계층 생성
        self.layers = OrderedDict()
        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['Relu1'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])

        self.lastLayer = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)

        return x

    # x : 입력 데이터, t : 정답 레이블
    def loss(self, x, t):
        y = self.predict(x)
        return self.lastLayer.forward(y,t)

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis = 1)
        if t.ndim != 1 : t = np.argmax(t, axis = 1)

        accuracy = np.sum(y==t)/float(x.shape[0])

        return accuracy

    # x : 입력 데이터, t : 정답 레이블
    def numerical_gradient(self, x, t):
        loss_W = lambda W: self.loss(x, t)

        grads = {}
        grads['W1'] = numerical_gradient(loss_W, self.params['W1'])
        grads['b1'] = numerical_gradient(loss_W, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_W, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_W, self.params['b2'])

        return grads

    def gradient(self, x, t):
        # 순전파
        self.loss(x, t)

        # 역전파
        dout = 1
        dout = self.lastLayer.backward(dout)

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)

        # 결과 저장
        grads = {}
        grads['W1'] = self.layers['Affine1'].dW
        grads['b1'] = self.layers['Affine1'].db
        grads['W2'] = self.layers['Affine2'].dW
        grads['b2'] = self.layers['Affine2'].db

        return grads

# 오차역전파법으로 구한 기울기 검증
# 데이터 읽기
(x_train, t_train), (x_test, t_test) = load_mnist(normalize= True, one_hot_label = True)

network = TwoLayerNet(input_size = 784, hidden_size = 50, output_size = 10)

x_batch = x_train[:3]
t_batch = t_train[:3]

grad_numerical = network.numerical_gradient(x_batch, t_batch)
grad_backprop = network.gradient(x_batch, t_batch)

# 각 가중치의 차이의 절댓값을 구한 후, 그 절댓값들의 평균을 냄
for key in grad_numerical.keys():
    diff = np.average( np.abs(grad_backprop[key] - grad_numerical[key]))
    print(key + ":" + str(diff))



# 오차역전파법을 사용한 학습 구현
# 데이터 읽기
(x_train, t_train), (x_test, t_test) = load_mnist(normalize= True, one_hot_label = True)

network = TwoLayerNet(input_size = 784, hidden_size = 50, output_size = 10)

iters_num = 10000
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.1

train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = max(train_size / batch_size, 1)

for i in range(iters_num):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    # 오차역전파법으로 기울기 구하기
    grad = network.gradient(x_batch, t_batch)

    # 갱신
    for key in ('W1', 'b1', 'W2', 'b2'):
        network.params[key] -= learning_rate * grad[key]

    loss = network.loss(x_batch, t_batch)

    train_loss_list.append(loss)

    if i % iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        print(train_acc, test_acc)


class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr
    
    def update(self, params, grads):
        for key in params.keys():
            params[key] -= self.lr * grads[key]