# Nova Programming Language

> **Version 1 (v1.0) — Initial Release**  
> *Note: This is Version 1 of the Nova Programming Language. Our primary focus right now is actively developing, refining, and expanding the language core, compiler optimizations, and AI-native capabilities.*

**Nova** (`.nova`) is a fast, clean, indentation-based programming language designed to combine **Python-like readability** with **low-memory native execution** and **built-in AI/vector primitives**. Instead of wrapping numbers in heavy runtime objects, Nova infers types ahead of time and lowers vector operations into flat, contiguous memory structures.

**Live Web Playground:** https://nova-playground.varun-c12502.workers.dev

---

## Why Nova?

* **Minimal Boilerplate:** Indentation-based blocks (`:`) with no semicolons or curly braces.
* **Zero-Wrapper Memory Efficiency:** Scalar numbers and `vec[N]` arrays are stored as raw, unboxed values without dynamic object overhead.
* **AI-Ready by Design:** First-class `vec[N]` vector types, left-to-right data pipelines (`|>`), and `@parallel` loop directives are built directly into the language syntax.

---

## Core Syntax Guide

### 1. Variables & Type Inference

Declare variables using `let`. Nova automatically infers the underlying type (`int`, `float`, or `str`) from the assigned value:

```nova
let count = 10              # Inferred as int
let learning_rate = 0.01    # Inferred as float
let label = "Nova AI"       # Inferred as str
```

### 2. Functions

Define functions using `fn`, typed parameters, and an optional return type arrow `->`:

```nova
fn multiply_add(a: float, b: float, bias: float) -> float:
    return (a * b) + bias

fn main():
    let out = multiply_add(2.5, 4.0, 1.5)
    print(out)
```

* Every executable Nova program starts at `fn main():`.
* Use `#` for single-line comments.

### 3. Control Flow (`if` / `elif` / `else`)

```nova
fn classify_score(score: float) -> str:
    if score >= 0.85:
        return "High Match"
    elif score >= 0.50:
        return "Moderate Match"
    else:
        return "Low Match"
```

### 4. Loops & `@parallel` Execution

Use `for <var> in <start>..<end>:` for range loops (inclusive of `start`, exclusive of `end`). Add `@parallel` directly above a loop to hint parallel execution:

```nova
fn sum_range(n: int) -> int:
    let total = 0
    @parallel
    for i in 0..n:
        total += i
    return total
```

### 5. Native Fixed-Size Vectors (`vec[N]`)

Unlike dynamic lists, `vec[N]` declares a fixed-length numeric vector of size `N` with contiguous memory layout and element-wise scalar math:

```nova
fn scale_vector(v: vec[4], factor: float) -> vec[4]:
    return v * factor

fn main():
    let weights: vec[4] = [0.2, 0.4, 0.6, 0.8]
    let scaled = scale_vector(weights, 2.0)
    print(scaled)
```

### 6. The Data Pipeline Operator (`|>`)

Chain transformations cleanly from left to right using `|>`. The output of the left expression is passed automatically as the first argument to the next function:

```nova
# Equivalent to: dot_product(normalize(query), doc)
let score = query |> normalize() |> dot_product(doc)
```

---

## Repository Structure

```text
├── public/
│   └── index.html          # Black & Gold Nova Web Playground (Self-contained)
├── src/
│   └── index.js            # Cloudflare Worker API (/api/share, /api/snippet/:id)
├── compiler/
│   └── novac.py            # Local CLI Nova Compiler
├── examples/
│   ├── test.nova           # AI Vector Similarity & Calculator sample
│   ├── ai_similarity.nova  # AI Cosine Similarity sample
│   └── calculator.nova     # Arithmetic & conditional branching sample
├── tests/
│   └── test_novac.py       # Compiler unit tests
├── wrangler.toml           # Cloudflare Pages & Workers configuration
├── package.json            # Node / Wrangler scripts
└── requirements.txt        # Local compiler development dependencies
```

---

## Getting Started (Web Playground & Local CLI)

### Option A: Live Web Playground (Cloudflare)

Open **https://nova-playground.varun-c12502.workers.dev** — no installation required. Use `file.nova` to write your own code, `demo.nova` to run the built-in AI vector similarity & calculator demo, and **Share** to generate persistent snippet links.

### Option B: Local Web Playground + Worker API

```bash
npm install
npm run dev
```

Open `http://localhost:8787` to use the Black & Gold Nova Web Playground (`file.nova` for your code, `demo.nova` for the sample program).

### Option C: Local CLI Compiler

```bash
# Compile a Nova program into a native executable
python compiler/novac.py examples/test.nova

# Run the compiled program
./examples/test.out
```

### Option D: Deploy to Cloudflare

1. Create a KV namespace and update `id` in `wrangler.toml`:
   ```bash
   npx wrangler kv namespace create NOVA_SNIPPETS
   ```
2. Deploy:
   ```bash
   npm run deploy
   ```

---

## Version 1 Scope & Development Roadmap

- [x] **v1.0 (Current):** Core indentation grammar, static type inference (`int`, `float`, `str`), `vec[N]` native vectors, `|>` pipeline operator, `@parallel` loops, and browser/CLI execution.
- [ ] **v1.1 (Next):** 2D matrix primitives (`mat[R, C]`), native matrix multiplication (`@`), and expanded math built-ins (`exp`, `log`, `relu`, `softmax`).
- [ ] **v1.2:** Multi-file module imports (`import math_utils`), structured records (`struct`), and richer compile-time error diagnostics.
- [ ] **v2.0:** Hardware-accelerated tensor kernels and standalone native toolchain packaging.
