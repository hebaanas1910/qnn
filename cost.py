# custom_qnn_loss_dynamic_linkedin.py
import pennylane as qml
import torch
import matplotlib.pyplot as plt
import time

class CustomSquaredErrorLoss:
    """Squared error loss for QNNs with dynamic streaming plots and PyTorch integration."""

    def __init__(self, ansatz, observables, device, interface="torch"):
        self.ansatz = ansatz
        self.observables = observables
        self.device = device
        self.interface = interface

        @qml.qnode(device, interface=interface, diff_method="backprop")
        def circuit(params):
            ansatz(params, wires=device.wires)
            return [qml.expval(o) for o in observables]

        self.circuit = circuit
        self.loss_history = []

    def __call__(self, params, target, log=False, streaming=False):
        if not torch.is_tensor(target):
            target = torch.tensor(target, dtype=params.dtype, device=params.device)

        outputs = self.circuit(params)
        outputs = torch.stack(outputs) if isinstance(outputs, list) else outputs

        loss = (outputs - target) ** 2

# Save for plotting (detach to CPU/numpy)
        self.loss_history.append(loss.detach().cpu().numpy())

        if log:
            print("Loss:", loss.detach().cpu().numpy())

        if streaming:
            self._stream_plot()

        return loss

    def _stream_plot(self):
        """Dynamic, LinkedIn-ready streaming plot"""
        plt.clf()
        history = self.loss_history
        num_observables = len(history[0])
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for i in range(num_observables):
            plt.plot([h[i] for h in history], marker='o', markersize=4,
                     linewidth=2, color=colors[i % len(colors)],
                     label=f"Observable {i}")

            # annotate last value
            plt.text(len(history)-1, history[-1][i], f"{history[-1][i]:.2e}",
                     fontsize=9, color=colors[i % len(colors)], fontweight='bold')

        plt.title("QNN Training Loss Dynamics", fontsize=16, fontweight='bold')
        plt.xlabel("Iteration / Epoch", fontsize=14)
        plt.ylabel("Squared Error Loss", fontsize=14)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.pause(0.01)
        plt.draw()

# Example usage

if __name__ == "__main__":
    dev = qml.device("default.qubit", wires=3)

    def ansatz(params, **kwargs):
        # richer ansatz for dynamics
        for i, phi in enumerate(params):
            qml.RX(phi, wires=i)
            qml.RY(phi/2, wires=i)
        qml.CNOT(wires=[0, 1])
        qml.CNOT(wires=[1, 2])

    observables = [
        qml.PauliZ(0),
        qml.PauliX(1),
        qml.PauliZ(2) @ qml.PauliZ(0)
    ]
    loss_fn = CustomSquaredErrorLoss(ansatz, observables, dev, interface="torch")

    # random initial parameters
    torch.manual_seed(42)
    params = torch.rand(3, requires_grad=True)
    target = torch.tensor([0.8, -0.3, 0.5])

    plt.ion()  # interactive mode for streaming
    lr = 0.1
    for epoch in range(50):  # training iterations
        loss = loss_fn(params, target, log=True, streaming=True)
        grad = torch.autograd.grad(torch.sum(loss), params)[0]
        params = params - lr * grad
        params.requires_grad_(True)  # re-enable gradient tracking
        time.sleep(0.05)

    plt.ioff()
    plt.show()
