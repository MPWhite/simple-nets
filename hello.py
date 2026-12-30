from http.cookiejar import request_host

import torch


STEP = 0.0001

if __name__ == "__main__":
    training_inputs = torch.tensor([
        [2.],
        [4.],
        [6.],
        [8.],
        [10.]
    ], requires_grad=True)

    expected_outputs = torch.tensor([
        [10.],
        [20.],
        [30.],
        [40.],
        [50.]
    ], requires_grad=True)

    w1s = torch.randn(1, 3, requires_grad=True)
    b1s = torch.randn(3, requires_grad=True)

    w2s = torch.randn(3, 3, requires_grad=True)
    b2s = torch.randn(3, requires_grad=True)

    w3s = torch.randn(3, 1, requires_grad=True)
    b3s = torch.randn(1, requires_grad=True)


    for epoch in range(10000):
        def forward_pass(inputs):
            h1 = (inputs @ w1s) + b1s
            h2 =  (h1 @ w2s) + b2s
            y = (h2 @ w3s) + b3s

            return y


        results = forward_pass(inputs=training_inputs)

        # Compute the loss
        loss = (expected_outputs - results).pow(2).mean()
        print('LOSS', loss.item())


        # Compute the gradients
        loss.backward()

        # Update the weights and biases without tracking gradients
        with torch.no_grad():
            w1s -= STEP * w1s.grad
            w1s.grad.zero_()
            b1s -= STEP * b1s.grad
            b1s.grad.zero_()
            w2s -= STEP * w2s.grad
            w2s.grad.zero_()
            b2s -= STEP * b2s.grad
            b2s.grad.zero_()
            w3s -= STEP * w3s.grad
            w3s.grad.zero_()
            b3s -= STEP * b3s.grad
            b3s.grad.zero_()



    print('FUCK')

    test_x = torch.tensor([[70.]])

    test_y = forward_pass(test_x)
    print(test_y)




















