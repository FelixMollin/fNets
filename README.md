# fNets

**A neural network package for models that grow with your data.**

fNets helps you build small, easy-to-understand neural networks when you only have a little training data today, but expect more tomorrow. Instead of retraining from scratch every time, you can keep integrating new samples into your model.

A use case could be in stock data: every new trade is valuable data, and your model should be able to learn from it as it arrives.

## Features

- **Easy to understand:** simple network structures you can reason about
- **Lightweight:** small networks that can run on constrained devices
- **Incremental:** perpetually integrate new training data
- **Scalable:** grow your network as your dataset grows

## Illustration

<img src="assets/illustration.svg" alt="fNets illustration: a small network trained on a few samples, then receiving new data, then scaled up to a larger network" width="100%" />

## Installation

Install directly from GitHub with pip:

```bash
pip install git+https://github.com/FelixMollin/fNets
```

Then import it in your Python project:

```python
import fNets
```

> **Note:** This requires [Git](https://git-scm.com/) to be installed. For more help installing Python packages from GitHub, see [this Stack Overflow thread](https://stackoverflow.com/questions/15268953/how-to-install-python-package-from-github).

## Reporting bugs

Found a bug or have an idea for an improvement? Please open an issue in the [GitHub Issues tab](https://github.com/FelixMollin/fNets/issues) and include:

- what you expected to happen and what happened instead
- a minimal code snippet to reproduce the problem
- your Python version and operating system

## Project status

fNets is an open project and work is ongoing. APIs may change.

### Known issues

- **Saving and loading `FFNet`:** the `List` type is not yet serialized to JSON, so saved models cannot currently be read back in.

## Contributing

Contributions are welcome. Feel free to fork the repository and open a pull request, or start a discussion in an issue first if you're planning a larger change.
