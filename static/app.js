const API = "/api/todos";
let currentFilter = "all";

// --- API helpers ---

async function fetchTodos() {
    const res = await fetch(API);
    return res.json();
}

async function createTodo(text) {
    const res = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
    });
    return res.json();
}

async function updateTodo(id, updates) {
    const res = await fetch(`${API}/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(updates),
    });
    return res.json();
}

async function deleteTodo(id) {
    await fetch(`${API}/${id}`, { method: "DELETE" });
}

async function clearCompleted() {
    await fetch(`${API}/clear-completed`, { method: "POST" });
}

// --- Rendering ---

function renderTodos(todos) {
    const list = document.getElementById("todo-list");
    const footer = document.getElementById("todo-footer");
    const itemsLeft = document.getElementById("items-left");

    const filtered = todos.filter((t) => {
        if (currentFilter === "active") return !t.completed;
        if (currentFilter === "completed") return t.completed;
        return true;
    });

    list.innerHTML = "";
    filtered.forEach((todo) => {
        const li = document.createElement("li");
        li.className = "todo-item" + (todo.completed ? " completed" : "");

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.checked = todo.completed;
        checkbox.addEventListener("change", async () => {
            await updateTodo(todo.id, { completed: !todo.completed });
            await refresh();
        });

        const span = document.createElement("span");
        span.className = "todo-text";
        span.textContent = todo.text;

        const delBtn = document.createElement("button");
        delBtn.className = "delete-btn";
        delBtn.textContent = "\u00d7";
        delBtn.title = "Delete";
        delBtn.addEventListener("click", async () => {
            await deleteTodo(todo.id);
            await refresh();
        });

        li.append(checkbox, span, delBtn);
        list.appendChild(li);
    });

    const activeCount = todos.filter((t) => !t.completed).length;
    const completedCount = todos.filter((t) => t.completed).length;

    if (todos.length > 0) {
        footer.classList.remove("hidden");
        itemsLeft.textContent = `${activeCount} item${activeCount !== 1 ? "s" : ""} left`;
        document.getElementById("clear-completed").style.display =
            completedCount > 0 ? "inline" : "none";
    } else {
        footer.classList.add("hidden");
    }
}

async function refresh() {
    const todos = await fetchTodos();
    renderTodos(todos);
}

// --- Event listeners ---

document.getElementById("todo-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("todo-input");
    const text = input.value.trim();
    if (!text) return;
    await createTodo(text);
    input.value = "";
    await refresh();
});

document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        document.querySelector(".filter-btn.active").classList.remove("active");
        btn.classList.add("active");
        currentFilter = btn.dataset.filter;
        refresh();
    });
});

document.getElementById("clear-completed").addEventListener("click", async () => {
    await clearCompleted();
    await refresh();
});

// --- Init ---
refresh();
