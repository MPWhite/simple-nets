import torch
import struct


def read_minst():
    # with open('../data/train-images-idx3-ubyte', 'rb') as f:
    with open('../data/train-labels-idx1-ubyte', 'rb') as f:
        labels = struct.unpack('q', f.read(8))
        print(labels)


if __name__ == "__main__":
    read_minst()
