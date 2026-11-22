/* Small fetch wrapper with the lab's structured error format. */

export class ApiError extends Error {
  constructor(message, details, suggestion, status) {
    super(message);
    this.name = "ApiError";
    this.details = details;
    this.suggestion = suggestion;
    this.status = status;
  }
}

export async function api(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  const contentType = response.headers.get("content-type") || "";
  let body;
  if (contentType.includes("application/json")) {
    body = await response.json();
  } else {
    body = await response.text();
  }
  if (!response.ok) {
    const error = body && body.error ? body.error : {};
    throw new ApiError(
      error.message || `Request failed (${response.status}).`,
      error.details,
      error.suggestion,
      response.status,
    );
  }
  return body;
}

export function postJson(url, payload) {
  return api(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function putJson(url, payload) {
  return api(url, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
