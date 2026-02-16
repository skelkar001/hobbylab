"""Todo List Web Application."""

import uuid

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# In-memory todo storage (list of dicts)
todos: list[dict] = []


def find_todo(todo_id: str) -> dict | None:
    for todo in todos:
        if todo["id"] == todo_id:
            return todo
    return None


# --- Pages ---

@app.route("/")
def index():
    return render_template("index.html")


# --- API ---

@app.route("/api/todos", methods=["GET"])
def get_todos():
    return jsonify(todos)


@app.route("/api/todos", methods=["POST"])
def add_todo():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400

    todo = {
        "id": uuid.uuid4().hex,
        "text": text,
        "completed": False,
    }
    todos.append(todo)
    return jsonify(todo), 201


@app.route("/api/todos/<todo_id>", methods=["PATCH"])
def update_todo(todo_id: str):
    todo = find_todo(todo_id)
    if todo is None:
        return jsonify({"error": "not found"}), 404

    data = request.get_json()
    if "text" in data:
        todo["text"] = data["text"].strip()
    if "completed" in data:
        todo["completed"] = bool(data["completed"])

    return jsonify(todo)


@app.route("/api/todos/<todo_id>", methods=["DELETE"])
def delete_todo(todo_id: str):
    todo = find_todo(todo_id)
    if todo is None:
        return jsonify({"error": "not found"}), 404

    todos.remove(todo)
    return "", 204


@app.route("/api/todos/clear-completed", methods=["POST"])
def clear_completed():
    global todos
    todos = [t for t in todos if not t["completed"]]
    return "", 204


if __name__ == "__main__":
    app.run(debug=True, port=5000)
