
import numpy as np
from sklearn import preprocessing
from numpy import random


def show_accuracy(predictLabel, Label):
    Label = np.ravel(Label).tolist()
    predictLabel = np.asarray(predictLabel).tolist()
    count = 0
    for i in range(len(Label)):
        if Label[i] == predictLabel[i]:
            count += 1
    return round(count / len(Label), 5)


class scaler:
    def __init__(self, eps=1e-6):
        self._mean = 0
        self._std = 0
        self._eps = eps

    def fit_transform(self, traindata):
        traindata = np.asarray(traindata, dtype=np.float32)
        self._mean = traindata.mean(axis=0)
        self._std = traindata.std(axis=0)
        self._std = np.where(self._std < self._eps, 1.0, self._std)
        return (traindata - self._mean) / self._std

    def transform(self, testdata):
        testdata = np.asarray(testdata, dtype=np.float32)
        return (testdata - self._mean) / self._std


class node_generator:
    def __init__(self, whiten=False):
        self.Wlist = []
        self.blist = []
        self.nonlinear = None
        self.whiten = whiten

    def sigmoid(self, data):
        data = np.clip(data, -50, 50)
        return 1.0 / (1.0 + np.exp(-data))

    def linear(self, data):
        return data

    def tanh(self, data):
        return np.tanh(data)

    def relu(self, data):
        return np.maximum(data, 0)

    def orth(self, W):
        W = W.copy()
        for i in range(W.shape[1]):
            w = np.mat(W[:, i].copy()).T
            w_sum = 0
            for j in range(i):
                wj = np.mat(W[:, j].copy()).T
                w_sum += (w.T.dot(wj))[0, 0] * wj
            w -= w_sum
            norm = np.sqrt(w.T.dot(w))
            if norm < 1e-8:
                w = np.random.randn(*w.shape)
                norm = np.sqrt(w.T.dot(w))
            w = w / norm
            W[:, i] = np.ravel(w)
        return W

    def generator(self, shape, times):
        for _ in range(times):
            W = 2 * random.random(size=shape) - 1
            if self.whiten:
                W = self.orth(W)
            b = 2 * random.random() - 1
            yield (W.astype(np.float32), np.float32(b))

    def generator_nodes(self, data, times, batchsize, nonlinear):
        self.Wlist = [elem[0] for elem in self.generator((data.shape[1], batchsize), times)]
        self.blist = [elem[1] for elem in self.generator((data.shape[1], batchsize), times)]
        self.nonlinear = {
            'linear': self.linear,
            'sigmoid': self.sigmoid,
            'tanh': self.tanh,
            'relu': self.relu
        }[nonlinear]

        nodes = self.nonlinear(data.dot(self.Wlist[0]) + self.blist[0])
        for i in range(1, len(self.Wlist)):
            nodes = np.column_stack((nodes, self.nonlinear(data.dot(self.Wlist[i]) + self.blist[i])))
        return nodes.astype(np.float32)

    def transform(self, testdata):
        testnodes = self.nonlinear(testdata.dot(self.Wlist[0]) + self.blist[0])
        for i in range(1, len(self.Wlist)):
            testnodes = np.column_stack((testnodes, self.nonlinear(testdata.dot(self.Wlist[i]) + self.blist[i])))
        return testnodes.astype(np.float32)

    def update(self, otherW, otherb):
        self.Wlist += otherW
        self.blist += otherb


class broadnet_enhmap:
    def __init__(self,
                 maptimes=10,
                 enhencetimes=10,
                 traintimes=100,
                 map_function='linear',
                 enhence_function='linear',
                 batchsize='auto',
                 acc=1,
                 mapstep=1,
                 enhencestep=1,
                 reg=0.001):

        self._maptimes = maptimes
        self._enhencetimes = enhencetimes
        self._batchsize = batchsize
        self._traintimes = traintimes
        self._acc = acc
        self._mapstep = mapstep
        self._enhencestep = enhencestep
        self._reg = reg
        self._map_function = map_function
        self._enhence_function = enhence_function

        self.W = None
        self.pesuedoinverse = None

        self.normalscaler = scaler()
        self.onehotencoder = preprocessing.OneHotEncoder(sparse=False)
        self.mapping_generator = node_generator()
        self.enhence_generator = node_generator(whiten=True)
        self.local_mapgeneratorlist = []
        self.local_enhgeneratorlist = []

        self._fit_X_scaled = None
        self._fit_Y_onehot = None
        self.n_classes_ = None

    def _ensure_2d_label(self, label):
        label = np.asarray(label)
        if label.ndim == 1:
            label = label.reshape(-1, 1)
        return label

    def pinv(self, A):
        A = np.asarray(A, dtype=np.float32)
        eye = np.eye(A.shape[1], dtype=np.float32)
        return np.mat(self._reg * eye + A.T.dot(A)).I.dot(A.T)

    def decode(self, Y_onehot):
        Y_onehot = np.asarray(Y_onehot)
        return np.argmax(Y_onehot, axis=1)

    def accuracy(self, predictlabel, label):
        label = np.ravel(label).tolist()
        predictlabel = np.asarray(predictlabel).tolist()
        count = 0
        for i in range(len(label)):
            if label[i] == predictlabel[i]:
                count += 1
        return round(count / len(label), 5)

    def fit(self, oridata, orilabel):
        oridata = np.asarray(oridata, dtype=np.float32)
        orilabel = np.asarray(orilabel)

        if self._batchsize == 'auto':
            self._batchsize = oridata.shape[1]

        data = self.normalscaler.fit_transform(oridata)
        label = self.onehotencoder.fit_transform(self._ensure_2d_label(orilabel))
        self.n_classes_ = label.shape[1]

        self.local_mapgeneratorlist = []
        self.local_enhgeneratorlist = []

        mappingdata = self.mapping_generator.generator_nodes(
            data, self._maptimes, self._batchsize, self._map_function
        )
        enhencedata = self.enhence_generator.generator_nodes(
            mappingdata, self._enhencetimes, self._batchsize, self._enhence_function
        )
        inputdata = np.column_stack((mappingdata, enhencedata)).astype(np.float32)

        self.pesuedoinverse = self.pinv(inputdata)
        self.W = self.pesuedoinverse.dot(label)

        self._fit_X_scaled = data.copy()
        self._fit_Y_onehot = label.copy()

        Y = self.predict(oridata)
        accuracy, i = self.accuracy(Y, orilabel), 0

        while i < self._traintimes and accuracy < self._acc:
            Y = self.adding_predict(oridata, orilabel, self._mapstep, self._enhencestep, self._batchsize)
            accuracy = self.accuracy(Y, orilabel)
            i += 1

    def decision_function(self, testdata):
        testdata = self.normalscaler.transform(testdata)
        test_inputdata = self.transform(testdata)
        return np.asarray(test_inputdata.dot(self.W), dtype=np.float32)

    def predict_proba(self, testdata):
        logits = self.decision_function(testdata)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def predict(self, testdata):
        return self.decode(self.decision_function(testdata))

    def transform(self, data):
        mappingdata = self.mapping_generator.transform(data)
        enhencedata = self.enhence_generator.transform(mappingdata)
        inputdata = np.column_stack((mappingdata, enhencedata))
        for elem1, elem2 in zip(self.local_mapgeneratorlist, self.local_enhgeneratorlist):
            extra_map = elem1.transform(data)
            inputdata = np.column_stack((inputdata, extra_map))
            inputdata = np.column_stack((inputdata, elem2.transform(mappingdata)))
        return np.asarray(inputdata, dtype=np.float32)

    def adding_nodes(self, data, label, mapstep=1, enhencestep=1, batchsize='auto'):
        if batchsize == 'auto':
            batchsize = data.shape[1]

        mappingdata = self.mapping_generator.transform(data)
        inputdata = self.transform(data)

        localmap_generator = node_generator()
        extramap_nodes = localmap_generator.generator_nodes(data, mapstep, batchsize, self._map_function)

        localenhence_generator = node_generator(whiten=True)
        extraenh_nodes = localenhence_generator.generator_nodes(
            mappingdata, enhencestep, batchsize, self._enhence_function
        )
        extra_nodes = np.column_stack((extramap_nodes, extraenh_nodes))

        D = self.pesuedoinverse.dot(extra_nodes)
        C = extra_nodes - inputdata.dot(D)
        BT = self.pinv(C) if np.allclose(C, 0) else np.mat(
            (D.T.dot(D) + np.eye(D.shape[1], dtype=np.float32))
        ).I.dot(D.T).dot(self.pesuedoinverse)

        self.W = np.row_stack((self.W - D.dot(BT).dot(label), BT.dot(label)))
        self.pesuedoinverse = np.row_stack((self.pesuedoinverse - D.dot(BT), BT))
        self.local_mapgeneratorlist.append(localmap_generator)
        self.local_enhgeneratorlist.append(localenhence_generator)

        if self._fit_X_scaled is not None and self._fit_Y_onehot is not None:
            self._fit_X_scaled = np.row_stack((self._fit_X_scaled, data))
            self._fit_Y_onehot = np.row_stack((self._fit_Y_onehot, label))

    def adding_predict(self, data, label, mapstep=1, enhencestep=1, batchsize='auto'):
        data = self.normalscaler.transform(data)
        label = self.onehotencoder.transform(self._ensure_2d_label(label))
        self.adding_nodes(data, label, mapstep, enhencestep, batchsize)
        test_inputdata = self.transform(data)
        return self.decode(test_inputdata.dot(self.W))

    def incremental_input(self, traindata, extratraindata, extratrainlabel):
        data = self.normalscaler.transform(traindata)
        data = self.transform(data)

        xdata = self.normalscaler.transform(extratraindata)
        xdata = self.transform(xdata).T
        xlabel = self.onehotencoder.transform(self._ensure_2d_label(extratrainlabel)).T

        DT = xdata.T.dot(self.pesuedoinverse)
        CT = xdata.T - DT.dot(data)
        B = self.pinv(CT) if np.allclose(CT.T, 0) else self.pesuedoinverse.dot(DT.T).dot(
            np.mat((DT.dot(DT.T) + np.eye(DT.shape[0], dtype=np.float32))).I
        )

        self.W = self.W + B.dot((xlabel.T - xdata.T.dot(self.W)))
        self.pesuedoinverse = np.column_stack((self.pesuedoinverse - B.dot(DT), B))

        if self._fit_X_scaled is not None and self._fit_Y_onehot is not None:
            xdata_raw_scaled = self.normalscaler.transform(extratraindata)
            self._fit_X_scaled = np.row_stack((self._fit_X_scaled, xdata_raw_scaled))
            self._fit_Y_onehot = np.row_stack((self._fit_Y_onehot, xlabel.T))

    def partial_fit_labeled(self, extratraindata, extratrainlabel, traindata=None):
        if traindata is None:
            if self._fit_X_scaled is None:
                raise ValueError("No previous fitted data found. Please call fit() first or pass traindata.")
            traindata_raw = self.inverse_scale(self._fit_X_scaled)
        else:
            traindata_raw = np.asarray(traindata, dtype=np.float32)
        self.incremental_input(traindata_raw, extratraindata, extratrainlabel)

    def partial_fit_unlabeled(self, extradata, pseudo_label, confidence, conf_thresh=0.95, sample_weight=True):
        confidence = np.asarray(confidence).reshape(-1)
        keep = confidence >= conf_thresh
        if keep.sum() == 0:
            return 0

        X_keep = np.asarray(extradata, dtype=np.float32)[keep]
        y_keep = np.asarray(pseudo_label)[keep]

        if sample_weight:
            conf_keep = confidence[keep]
            repeat_n = np.clip(np.round(conf_keep * 3).astype(int), 1, 3)
            X_rep = np.repeat(X_keep, repeat_n, axis=0)
            y_rep = np.repeat(y_keep, repeat_n, axis=0)
        else:
            X_rep = X_keep
            y_rep = y_keep

        self.partial_fit_labeled(X_rep, y_rep)
        return int(keep.sum())

    def inverse_scale(self, scaled_data):
        scaled_data = np.asarray(scaled_data, dtype=np.float32)
        return scaled_data * self.normalscaler._std + self.normalscaler._mean
