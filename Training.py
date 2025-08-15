from sklearn.datasets import fetch_openml

print("MNIST dataset loaded")
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist.data, mnist.target.astype(int)

