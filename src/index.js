export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // Save a shared Nova snippet
    if (request.method === "POST" && url.pathname === "/api/share") {
      try {
        const body = await request.json();
        if (!body.code || typeof body.code !== "string" || body.code.length > 50000) {
          return new Response(JSON.stringify({ error: "Invalid Nova source payload" }), {
            status: 400,
            headers: { "Content-Type": "application/json" }
          });
        }
        const id = crypto.randomUUID().slice(0, 8);
        if (env.NOVA_SNIPPETS) {
          await env.NOVA_SNIPPETS.put(
            id,
            JSON.stringify({
              filename: body.filename || "test.nova",
              code: body.code,
              createdAt: Date.now()
            }),
            { expirationTtl: 60 * 60 * 24 * 30 }
          );
        }
        return new Response(JSON.stringify({ id }), {
          headers: { "Content-Type": "application/json" }
        });
      } catch (err) {
        return new Response(JSON.stringify({ error: "Failed to share snippet" }), {
          status: 500,
          headers: { "Content-Type": "application/json" }
        });
      }
    }

    // Load a shared Nova snippet
    if (request.method === "GET" && url.pathname.startsWith("/api/snippet/")) {
      const id = url.pathname.replace("/api/snippet/", "").trim();
      if (!env.NOVA_SNIPPETS) {
        return new Response(JSON.stringify({ error: "KV storage not bound" }), {
          status: 404,
          headers: { "Content-Type": "application/json" }
        });
      }
      const data = await env.NOVA_SNIPPETS.get(id);
      if (!data) {
        return new Response(JSON.stringify({ error: "Snippet not found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" }
        });
      }
      return new Response(data, {
        headers: { "Content-Type": "application/json" }
      });
    }

    // Serve static frontend assets from ./public
    return env.ASSETS.fetch(request);
  }
};
