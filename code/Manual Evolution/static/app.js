document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-tab]").forEach((button) => button.addEventListener("click", () => {
    document.querySelectorAll("[data-tab]").forEach((item) => item.classList.toggle("active", item === button));
    document.querySelectorAll("[data-panel]").forEach((panel) => panel.classList.toggle("active", panel.dataset.panel === button.dataset.tab));
  }));

  const guide = document.querySelector("#guide-dialog");
  document.querySelector("[data-open-guide]")?.addEventListener("click", () => guide.showModal());
  const viewer = document.querySelector("#image-dialog");
  document.querySelectorAll("[data-open-viewer]").forEach((button) => button.addEventListener("click", () => viewer.showModal()));
  document.querySelectorAll("[data-close-dialog]").forEach((button) => button.addEventListener("click", () => button.closest("dialog").close()));
  document.querySelectorAll("dialog").forEach((dialog) => dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  }));

  const completeDialog = document.querySelector("#complete-dialog");
  document.querySelector("[data-open-complete]")?.addEventListener("click", () => completeDialog.showModal());

  const textarea = document.querySelector("textarea[name=comment]");
  const counter = document.querySelector("[data-comment-count]");
  if (textarea && counter) {
    const update = () => { counter.textContent = textarea.value.length; };
    textarea.addEventListener("input", update); update();
  }

  const ratingForm = document.querySelector("#factor-rating-form");
  if (ratingForm) {
    const requireEvidence = ratingForm.dataset.requireScoredEvidence === "1";

    const updateFactor = (card) => {
      const selected = card.querySelector("input[type=radio]:checked")?.value || "";
      const reason = card.querySelector("[data-status-reason]");
      const reasonLabel = reason.closest("label");
      const evidence = card.querySelector("[data-evidence]");
      const needsReason = selected === "not_applicable" || selected === "cannot_assess";
      reason.required = needsReason;
      reasonLabel.classList.toggle("active", needsReason);
      if (!needsReason && reason.value) reason.value = "";
      evidence.required = requireEvidence && selected.startsWith("score_");
      card.dataset.factorStatus = selected || "unanswered";
    };

    const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
    const updateResults = () => {
      const results = [];
      ratingForm.querySelectorAll("[data-dimension]").forEach((section) => {
        const naToggle = section.querySelector("[data-dimension-na]");
        const output = section.querySelector("[data-dimension-result]");
        if (naToggle?.checked) {
          output.textContent = "Not applicable";
          results.push({ status: "not_applicable" });
          return;
        }
        const cards = [...section.querySelectorAll("[data-factor]")];
        const choices = cards.map((card) => card.querySelector("input[type=radio]:checked")?.value || "");
        const scored = choices.filter((choice) => choice.startsWith("score_")).map((choice) => Number(choice.slice(6)));
        const answered = choices.filter(Boolean).length;
        if (answered < cards.length) {
          output.textContent = `${answered} / ${cards.length} answered`;
          results.push({ status: "unanswered" });
        } else if (choices.includes("cannot_assess")) {
          const provisional = scored.length ? mean(scored) : null;
          output.textContent = provisional === null ? "Incomplete · no provisional mean" : `Incomplete · provisional ${provisional.toFixed(2)}`;
          results.push({ status: "incomplete", provisional });
        } else {
          const score = mean(scored);
          output.textContent = `Complete · ${score.toFixed(2)}`;
          results.push({ status: "complete", score });
        }
      });
      const overall = ratingForm.querySelector("[data-overall-result]");
      if (results.some((result) => result.status === "unanswered")) {
        overall.textContent = "Complete all factors to calculate";
      } else if (results.some((result) => result.status === "incomplete")) {
        const completeScores = results.filter((result) => result.status === "complete").map((result) => result.score);
        overall.textContent = completeScores.length ? `Incomplete · provisional ${mean(completeScores).toFixed(2)}` : "Incomplete · no provisional mean";
      } else {
        const completeScores = results.filter((result) => result.status === "complete").map((result) => result.score);
        overall.textContent = completeScores.length ? `Complete · ${mean(completeScores).toFixed(2)}` : "Not applicable";
      }
    };

    const updateNa = (toggle) => {
      const section = toggle.closest("[data-dimension]");
      const list = section.querySelector("[data-factor-list]");
      const reason = section.querySelector("[data-dimension-na-reason]");
      list.classList.toggle("dimension-disabled", toggle.checked);
      reason.required = toggle.checked;
      section.querySelectorAll("[data-factor] input, [data-factor] textarea").forEach((field) => {
        field.disabled = toggle.checked;
      });
      if (!toggle.checked && reason.value) reason.value = "";
      updateResults();
    };

    ratingForm.querySelectorAll("[data-factor]").forEach((card) => {
      card.querySelectorAll("input[type=radio]").forEach((input) => input.addEventListener("change", () => {
        updateFactor(card); updateResults();
      }));
      updateFactor(card);
    });
    ratingForm.querySelectorAll("[data-dimension-na]").forEach((toggle) => {
      toggle.addEventListener("change", () => updateNa(toggle));
      updateNa(toggle);
    });
    updateResults();

    ratingForm.addEventListener("submit", (event) => {
      if (!ratingForm.checkValidity()) {
        event.preventDefault();
        const invalid = ratingForm.querySelector(":invalid");
        invalid?.closest("details")?.setAttribute("open", "");
        invalid?.focus();
        ratingForm.reportValidity();
      }
    });
  }
});
