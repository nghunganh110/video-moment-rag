document.getElementById("signin-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector("button");
  const error = document.getElementById("signin-error");
  const token = document.getElementById("signin-token").value.trim();
  button.disabled = true;
  error.textContent = "";
  try {
    await apiJSON("/api/auth/media-session", {
      method: "POST",
      headers: {Authorization: "Bearer " + token},
    });
    sessionStorage.setItem(AUTH_TOKEN_KEY, token);
    const next = new URLSearchParams(location.search).get("next");
    location.replace(next === "/demo" ? "/demo" : "/app");
  } catch (failure) {
    error.textContent = failure.message;
    button.disabled = false;
  }
});
