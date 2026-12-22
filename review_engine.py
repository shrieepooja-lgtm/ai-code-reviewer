"""Local Python quality signals and a small, explainable logistic model."""

import ast
import copy
from dataclasses import dataclass

import numpy as np

from training_data import examples


@dataclass(frozen=True)
class Finding:
    title: str
    line: int
    explanation: str
    suggestion: str


class QualityVisitor(ast.NodeVisitor):
    def __init__(self):
        self.loops = 0
        self.loop_depth = 0
        self.max_loop_depth = 0
        self.branches = 0
        self.repeated_calls = 0
        self.findings = []

    def visit_FunctionDef(self, node):
        previous = self.loop_depth
        self.loop_depth = 0
        self.generic_visit(node)
        self.loop_depth = previous

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_For(self, node):
        self.loops += 1
        self.loop_depth += 1
        self.max_loop_depth = max(self.max_loop_depth, self.loop_depth)
        if self.loop_depth == 2:
            self.findings.append(Finding(
                "Nested loop", node.lineno,
                "A loop runs inside another loop. Work may grow quickly as inputs grow.",
                "Check whether a set, dictionary, or a single pass can replace the inner loop. "
                "Some tasks genuinely need every pair.",
            ))
        self.generic_visit(node)
        self.loop_depth -= 1

    visit_AsyncFor = visit_For
    visit_While = visit_For

    def visit_If(self, node):
        self.branches += 1
        self.generic_visit(node)

    def visit_IfExp(self, node):
        self.branches += 1
        self.generic_visit(node)

    def visit_Call(self, node):
        if self.loop_depth and isinstance(node.func, ast.Name):
            if node.func.id in {"sorted", "sum", "min", "max"}:
                self.repeated_calls += 1
                self.findings.append(Finding(
                    f"{node.func.id}() inside a loop", node.lineno,
                    "This operation is called on each iteration.",
                    "If its input stays the same, calculate it once before the loop. "
                    "Check the input before changing the code.",
                ))
        self.generic_visit(node)


def inspect_code(code):
    """Parse Python source without running it."""
    if len(code) > 30000:
        raise ValueError("Please use a snippet of 30,000 characters or fewer.")
    tree = ast.parse(code)
    visitor = QualityVisitor()
    visitor.visit(tree)
    nodes = sum(1 for _ in ast.walk(tree))
    features = np.array([
        visitor.loops, visitor.max_loop_depth, visitor.branches,
        visitor.repeated_calls, nodes,
    ], dtype=float)
    return {
        "loops": visitor.loops,
        "depth": visitor.max_loop_depth,
        "branches": visitor.branches,
        "nodes": nodes,
        "features": features,
        "findings": sorted(visitor.findings, key=lambda finding: finding.line),
    }


def refactor_preview(code):
    """Suggest one conservative loop-invariant calculation to review manually."""
    if len(code) > 30000:
        return None
    tree = ast.parse(code)
    builtins = {"sorted", "sum", "min", "max"}
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)

    loops = sorted((node for node in ast.walk(tree) if isinstance(node, ast.For)),
                   key=lambda node: (node.lineno, node.col_offset))
    for loop in loops:
        body_nodes = list(ast.walk(ast.Module(body=loop.body, type_ignores=[])))
        if any(isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef, ast.NamedExpr,
                                 ast.Await, ast.Yield, ast.YieldFrom)) for node in body_nodes):
            continue
        written = {node.id for node in ast.walk(loop.target)
                   if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        written.update(node.id for node in body_nodes
                       if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        calls = [node for node in body_nodes if isinstance(node, ast.Call)]
        for call in calls:
            if not (isinstance(call.func, ast.Name) and call.func.id in builtins - bound
                    and len(call.args) == 1 and not call.keywords
                    and isinstance(call.args[0], ast.Name)):
                continue
            argument = call.args[0].id
            if argument in written:
                continue
            # Skip visible mutation or other calls in the loop body.
            if any(other is not call and not (
                isinstance(other.func, ast.Attribute) and other.func.attr == "append"
                and isinstance(other.func.value, ast.Name) and other.func.value.id != argument
            ) for other in calls):
                continue
            name = f"_cached_{call.func.id}_{argument}"
            used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | bound
            while name in used:
                name += "_"
            target_line, target_col = loop.lineno, loop.col_offset
            function = call.func.id

            class ReplaceCall(ast.NodeTransformer):
                def visit_Call(self, node):
                    if (isinstance(node.func, ast.Name) and node.func.id == function
                            and len(node.args) == 1 and not node.keywords
                            and isinstance(node.args[0], ast.Name) and node.args[0].id == argument):
                        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)
                    return self.generic_visit(node)

            class Hoist(ast.NodeTransformer):
                def visit_For(self, node):
                    if (node.lineno, node.col_offset) != (target_line, target_col):
                        return self.generic_visit(node)
                    node.body = [ReplaceCall().visit(statement) for statement in node.body]
                    assignment = ast.Assign(
                        targets=[ast.Name(id=name, ctx=ast.Store())],
                        value=copy.deepcopy(call),
                    )
                    return [ast.copy_location(assignment, node), node]

            candidate = Hoist().visit(tree)
            return ast.unparse(ast.fix_missing_locations(candidate))
    return None


@dataclass
class ReviewModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float
    train_count: int
    test_count: int
    test_accuracy: float

    def score(self, features):
        normalized = (features - self.mean) / self.scale
        return float(_sigmoid(normalized @ self.weights + self.intercept)
                     .clip(0.0, 1.0))


def _sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40, 40)))


def train_model():
    """Fit logistic regression on synthetic examples with gradient descent."""
    rows = examples()
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]

    def arrays(items):
        return (
            np.stack([inspect_code(item["code"])["features"] for item in items]),
            np.array([item["label"] for item in items], dtype=float),
        )

    x_train, y_train = arrays(train)
    x_test, y_test = arrays(test)
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1
    x_train = (x_train - mean) / scale
    weights = np.zeros(x_train.shape[1])
    intercept = 0.0
    for _ in range(600):
        error = _sigmoid(x_train @ weights + intercept) - y_train
        weights -= 0.12 * (x_train.T @ error / len(train) + 0.08 * weights)
        intercept -= 0.12 * float(error.mean())
    prediction = _sigmoid(((x_test - mean) / scale) @ weights + intercept) >= 0.5
    accuracy = float((prediction == y_test).mean())
    return ReviewModel(mean, scale, weights, intercept, len(train), len(test), accuracy)
