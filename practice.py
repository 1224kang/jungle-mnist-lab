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

def softmax(a):
    c = np.max(a)
    exp_a = np.exp(a-c)
    sum_exp_a = np.sum(exp_a)
    y = exp_a / sum_exp_a

    return y

# print(softmax(a))

# a = np.array([0.3, 2.9, 4.0])
# y = softmax(a)
# print(y)
# print(np.sum(y))

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import pickle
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

    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size