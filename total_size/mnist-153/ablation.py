"""Compare the phase signal on held-out training examples only.

Run in the same directory as the trusted 153-byte phase.py classifier.
The first column of results keeps all 54 characters fixed. The second
refits a real-valued linear model for each feature set. This second model
is a diagnostic, and its weights do not fit into the submission.
"""
import numpy as np


def compare():
    from train_phase import images, Y, n, basis, train, std

    with open("phase.py", "rb") as stream:
        phase = stream.read()
    field = b"X*g(g(X)-X/4j)"
    if phase.count(field) != 1:
        raise ValueError("Expected the original phase.py")
    curvature, edge = basis(images)
    print("Field                       Fixed symbols     Real weights")
    for expression, amount in ((b"X*g(g(X))", 0.0), (field, .25), (b"X*g(g(X)+X/4j)", -.25)):
        code = compile(phase.replace(field, expression), "phase.py", "exec")
        fixed = 0
        for image, label in zip(images[n:], Y[n:]):
            scope = {"X": image}
            exec(code, scope)
            fixed += int(scope["p"] == label)
        x = std(curvature.real - amount * edge.imag)
        weights = train(x[:n], Y[:n], .00038, 180)
        real = int(((x[n:] @ weights).argmax(1) == Y[n:]).sum())
        print(f"{expression.decode():<27} {fixed:>5}/10000       {real:>5}/10000")


if __name__ == "__main__":
    compare()
