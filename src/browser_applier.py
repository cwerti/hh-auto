from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Literal

from playwright.sync_api import BrowserContext, Page, TimeoutError as PlaywrightTimeoutError, sync_playwright
from rich.console import Console

from src.llm import answer_question_heuristic


ApplyStatus = Literal[
    "applied",
    "skipped_already_applied",
    "skipped_test",
    "skipped_external",
    "skipped_user",
    "error",
]


@dataclass
class ApplyResult:
    status: ApplyStatus
    message: str = ""


class BrowserApplier:
    """Apply to hh.ru vacancies via a visible Playwright Chromium browser.

    Uses a persistent user profile so the user logs in manually once.
    Never attempts to bypass CAPTCHAs or anti-bot checks; if one appears,
    pauses and asks the user to resolve it directly in the visible browser.
    """

    def __init__(
        self,
        profile_dir: str | Path = "data/browser_profile",
        console: Console | None = None,
        wait_callback: Callable[[str], bool] | None = None,
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.console = console or Console()
        self.wait_callback = wait_callback
        self._pw = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None

    def _open_context(self) -> Page:
        if self._context is not None and self._page is not None:
            return self._page
        self._pw = sync_playwright().start()
        self._context = self._pw.chromium.launch_persistent_context(
            user_data_dir=str(self.profile_dir),
            headless=False,
            viewport={"width": 1280, "height": 900},
            locale="ru-RU",
        )
        self._page = self._context.pages[0] if self._context.pages else self._context.new_page()
        return self._page

    def close(self) -> None:
        if self._context is not None:
            self._context.close()
            self._context = None
            self._page = None
        if self._pw is not None:
            self._pw.stop()
            self._pw = None

    def __enter__(self) -> BrowserApplier:
        self._open_context()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def login(self) -> None:
        """Open hh.ru login page and wait for the user to sign in manually."""
        page = self._open_context()
        page.goto("https://hh.ru/account/login", wait_until="domcontentloaded")
        if self.wait_callback is not None:
            self.wait_callback(
                "Войдите в свой аккаунт hh.ru в открытом окне Chromium и нажмите «Продолжить / Готово»."
            )
            return
        self.console.print(
            "\n[bold cyan]Открыт браузер на странице входа hh.ru.[/bold cyan]\n"
            "1. Войдите в свой аккаунт hh.ru (по телефону, почте или через сервис).\n"
            "2. Убедитесь, что открылась ваша лента/личный кабинет соискателя.\n"
            "3. После этого вернитесь в терминал и нажмите [bold]Enter[/bold] — сессия сохранится.\n"
        )
        input("Нажмите Enter после успешного входа...")

    def _is_captcha_or_login(self, page: Page) -> bool:
        url = page.url.lower()
        if "/account/login" in url or "captcha" in url:
            return True
        captcha_selectors = [
            'img[src*="captcha"]',
            '[data-qa="captcha"]',
            'iframe[src*="captcha"]',
            'iframe[src*="smartcaptcha"]',
        ]
        for sel in captcha_selectors:
            if page.locator(sel).count() > 0:
                return True
        return False

    def _wait_manual_intervention(self, page: Page, reason: str) -> bool:
        """Ask the user to handle login/captcha manually in the open browser."""
        if self.wait_callback is not None:
            return self.wait_callback(reason)
        self.console.print(
            f"\n[bold yellow]Требуется ваше действие в браузере:[/bold yellow] {reason}\n"
            "Пройдите проверку или войдите в аккаунт в открытом окне Chrome.\n"
            "Нажмите [bold]Enter[/bold], чтобы продолжить, или введите [bold]s[/bold] + Enter, чтобы пропустить вакансию: "
        )
        ans = input().strip().lower()
        return ans != "s"

    def _is_already_applied(self, page: Page) -> bool:
        checks = [
            page.locator('[data-qa="vacancy-response-link-view-topic"]').first,
            page.get_by_text("Вы откликнулись", exact=False).first,
            page.get_by_text("Резюме доставлено", exact=False).first,
        ]
        for loc in checks:
            if loc.count() > 0 and loc.is_visible():
                return True
        return False

    def fetch_resumes(self) -> list[dict[str, str]]:
        """Load the list of candidate resumes created on hh.ru using the saved browser session."""
        page = self._open_context()
        page.goto("https://hh.ru/applicant/resumes", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(1500)
        if "/account/login" in page.url.lower():
            raise RuntimeError("Сессия hh.ru не найдена или истекла — сначала нажмите «Войти в hh.ru».")

        resumes: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        links = page.locator('a[data-qa="resume-title"]')
        if links.count() == 0:
            links = page.locator('a[href*="/resume/"]')

        for idx in range(links.count()):
            link = links.nth(idx)
            href = link.get_attribute("href") or ""
            match = re.search(r"/resume/([a-zA-Z0-9]+)", href)
            if not match:
                continue
            rid = match.group(1)
            if rid in seen_ids:
                continue
            title = (link.inner_text() or "").strip()
            if not title:
                continue
            seen_ids.add(rid)
            url = href if href.startswith("http") else f"https://hh.ru{href}"
            resumes.append({"id": rid, "title": title, "url": url})
        return resumes

    def fetch_applied_vacancy_ids(self, max_pages: int = 10) -> set[str]:
        """Collect vacancy IDs present in hh.ru negotiations (actual applied vacancies)."""
        page = self._open_context()
        applied_ids: set[str] = set()
        for pg in range(max_pages):
            page.goto(
                f"https://hh.ru/applicant/negotiations?page={pg}",
                wait_until="domcontentloaded",
                timeout=30000,
            )
            page.wait_for_timeout(1200)
            if "/account/login" in page.url.lower():
                raise RuntimeError("Сессия hh.ru не найдена или истекла — сначала нажмите «Войти в hh.ru».")
            items = page.locator('[data-qa="negotiations-item"]')
            if items.count() == 0:
                break
            links = page.locator('[data-qa="negotiations-item"] a[href*="/vacancy/"]')
            for i in range(links.count()):
                href = links.nth(i).get_attribute("href") or ""
                m = re.search(r"/vacancy/(\d+)", href)
                if m:
                    applied_ids.add(m.group(1))
        return applied_ids

    def _select_resume_if_needed(
        self,
        page: Page,
        resume_title: str | None,
        resume_id: str | None = None,
    ) -> None:
        dialog = page.locator('[role="dialog"]').first
        scope = dialog if dialog.count() > 0 else page

        if resume_title:
            current_title = scope.locator('[data-qa="resume-title"]').first
            if current_title.count() > 0 and current_title.is_visible():
                cur_text = (current_title.inner_text() or "").strip().lower()
                if resume_title.strip().lower() in cur_text:
                    return

        if resume_id:
            radio = scope.locator(f'input[value="{resume_id}"]').first
            if radio.count() > 0:
                if radio.is_visible():
                    radio.check(force=True)
                    page.wait_for_timeout(300)
                    return
                parent_label = scope.locator("label").filter(has=radio).first
                if parent_label.count() > 0 and parent_label.is_visible():
                    parent_label.click(timeout=5000)
                    page.wait_for_timeout(300)
                    return
                popup_item = scope.locator('[data-qa="vacancy-response-popup-resume"]').filter(has=radio).first
                if popup_item.count() > 0 and popup_item.is_visible():
                    popup_item.click(timeout=5000)
                    page.wait_for_timeout(300)
                    return

        if not resume_title:
            return

        # New hh.ru magritte modal uses a dropdown button containing [data-qa="resume-title"]
        dropdown = scope.locator('[role="button"]').filter(has=page.locator('[data-qa="resume-title"]')).first
        if dropdown.count() > 0 and dropdown.is_visible():
            try:
                dropdown.click(timeout=5000)
                page.wait_for_timeout(400)
                menu_candidates = [
                    page.locator('[role="listbox"] [role="option"]', has_text=resume_title).first,
                    page.locator('[role="option"]', has_text=resume_title).first,
                    page.locator('[data-qa="modal-overlay"] [data-qa="resume-title"]', has_text=resume_title).first,
                    scope.locator('[data-qa="resume-title"]', has_text=resume_title).first,
                    scope.locator("label", has_text=resume_title).first,
                ]
                for opt in menu_candidates:
                    if opt.count() > 0 and opt.is_visible():
                        opt.click(timeout=5000)
                        page.wait_for_timeout(300)
                        return
            except PlaywrightTimeoutError:
                return

        candidates = [
            scope.locator('[data-qa="vacancy-response-popup-resume"]', has_text=resume_title).first,
            scope.locator("label", has_text=resume_title).first,
            scope.locator('[data-qa="resume-title"]', has_text=resume_title).first,
        ]
        for option in candidates:
            if option.count() > 0 and option.is_visible():
                try:
                    option.click(timeout=5000)
                    page.wait_for_timeout(300)
                except PlaywrightTimeoutError:
                    pass
                return

    def _wait_after_respond_click(
        self,
        page: Page,
        timeout_ms: int = 7000,
        *,
        include_relocation: bool = True,
    ) -> None:
        selectors = [
            '[data-qa="vacancy-response-submit-popup"]',
            '[data-qa="vacancy-response-popup-form-letter-input"]',
            '[data-qa="task-body"]',
            '[data-qa="vacancy-response-letter-toggle"]',
            '[data-qa="vacancy-response-letter-submit"]',
        ]
        if include_relocation:
            selectors.append('[data-qa="relocation-warning-confirm"]')
        elapsed = 0
        step = 250
        while elapsed < timeout_ms:
            if "hh.ru" not in page.url.lower() or self._is_captcha_or_login(page):
                return
            for sel in selectors:
                loc = page.locator(sel).first
                if loc.count() > 0 and loc.is_visible():
                    return
            page.wait_for_timeout(step)
            elapsed += step

    def _find_visible_letter_input(self, page: Page):
        letter_selectors = [
            '[data-qa="vacancy-response-popup-form-letter-input"]',
            '[data-qa="vacancy-response-letter-input"]',
            'textarea[name="text"]',
            'textarea',
        ]
        for sel in letter_selectors:
            loc = page.locator(sel).first
            if loc.count() > 0 and loc.is_visible():
                return loc
        return None

    def _ensure_letter_filled(self, page: Page, cover_letter: str) -> bool:
        loc = self._find_visible_letter_input(page)
        if loc is None:
            toggle_selectors = [
                '[data-qa="add-cover-letter"]',
                '[data-qa="vacancy-response-letter-toggle"]',
                'button:has-text("Добавить сопроводительное")',
                'button:has-text("Сопроводительное письмо")',
                'a:has-text("Добавить сопроводительное")',
            ]
            for sel in toggle_selectors:
                toggle = page.locator(sel).first
                if toggle.count() > 0 and toggle.is_visible():
                    toggle.click()
                    elapsed = 0
                    while elapsed < 2000:
                        loc = self._find_visible_letter_input(page)
                        if loc is not None:
                            break
                        page.wait_for_timeout(200)
                        elapsed += 200
                    if loc is not None:
                        break
        if loc is not None:
            loc.fill(cover_letter)
            page.wait_for_timeout(300)
            return True
        return False

    def _collect_ui_error(self, page: Page) -> str:
        error_selectors = [
            '[role="dialog"] [role="alert"]',
            '[role="dialog"] [data-qa*="error"]',
            '[data-qa="hidden-resume-warning"]',
            '[data-qa*="error"]',
            '[role="alert"]',
        ]
        for sel in error_selectors:
            loc = page.locator(sel).first
            if loc.count() > 0 and loc.is_visible():
                txt = (loc.inner_text() or "").strip()
                if txt:
                    return txt[:300]
        return ""

    def _verify_submission(
        self,
        page: Page,
        captured: list[dict[str, object]],
        timeout_ms: int = 5000,
    ) -> tuple[bool, str]:
        elapsed = 0
        step = 250
        while elapsed < timeout_ms:
            for item in captured:
                st = int(item.get("status") or 0)
                if st >= 400:
                    body = str(item.get("body") or "").strip()
                    return False, f"HTTP {st}" + (f": {body[:200]}" if body else "")

            if self._is_already_applied(page):
                return True, ""

            dialog = page.locator('[role="dialog"]').first
            dialog_open = dialog.count() > 0 and dialog.is_visible()
            top_btn = page.locator('[data-qa="vacancy-response-link-top"]').first
            top_visible = top_btn.count() > 0 and top_btn.is_visible()

            if not dialog_open and not top_visible:
                return True, ""

            ui_err = self._collect_ui_error(page)
            for item in captured:
                st = int(item.get("status") or 0)
                body = str(item.get("body") or "")
                body_low = body.lower()
                if st in (200, 201, 204, 302) and not ui_err and '"error' not in body_low and "captcha" not in body_low:
                    if not dialog_open:
                        return True, ""

            page.wait_for_timeout(step)
            elapsed += step

        if self._is_captcha_or_login(page):
            return False, "появилась капча или запрос авторизации"

        ui_err = self._collect_ui_error(page)
        if ui_err:
            return False, ui_err

        if captured:
            last = captured[-1]
            return False, f"HTTP {last.get('status')}: {str(last.get('body') or '')[:200]}"

        return False, "отклик не подтверждён (кнопка «Откликнуться» осталась активной)"

    def _answer_questionnaire(
        self,
        page: Page,
        question_handler: Callable[[str, list[str], str], dict[str, Any]],
    ) -> int:
        tasks = page.locator('[data-qa="task-body"]')
        answered = 0
        for i in range(tasks.count()):
            task = tasks.nth(i)
            q_loc = task.locator('[data-qa="task-question"]').first
            question_text = (
                (q_loc.inner_text() if q_loc.count() > 0 else task.inner_text()) or ""
            ).strip()

            radios = task.locator('input[type="radio"]')
            checks = task.locator('input[type="checkbox"]')
            if radios.count() > 0 or checks.count() > 0:
                kind = "radio" if radios.count() > 0 else "checkbox"
                inputs = radios if kind == "radio" else checks
                labels = task.locator("label")
                options: list[str] = []
                option_targets = []

                count_opts = inputs.count()
                for idx in range(count_opts):
                    inp = inputs.nth(idx)
                    inp_id = inp.get_attribute("id")
                    lbl = task.locator(f'label[for="{inp_id}"]').first if inp_id else labels.nth(idx)
                    if lbl.count() == 0 and idx < labels.count():
                        lbl = labels.nth(idx)
                    opt_text = (lbl.inner_text() if lbl.count() > 0 else "").strip()
                    if not opt_text and lbl.count() == 0:
                        opt_text = f"Вариант {idx + 1}"
                    options.append(opt_text)
                    option_targets.append((inp, lbl))

                decision = question_handler(question_text, options, kind) or {}
                selected = [
                    int(idx)
                    for idx in (decision.get("selected_indices") or [0])
                    if isinstance(idx, int) and 0 <= idx < len(option_targets)
                ]
                if not selected:
                    selected = [0]
                if kind == "radio":
                    selected = selected[:1]

                for idx in selected:
                    inp, lbl = option_targets[idx]
                    if lbl.count() > 0 and lbl.is_visible():
                        lbl.click()
                    else:
                        inp.check(force=True)
                    page.wait_for_timeout(150)
                    if "свой вариант" in (options[idx] or "").lower():
                        ta = task.locator("textarea").first
                        if ta.count() > 0 and ta.is_visible():
                            ans_txt = str(decision.get("text") or "").strip() or "Имею релевантный опыт, готов обсудить на собеседовании."
                            ta.fill(ans_txt)
                            page.wait_for_timeout(150)
                answered += 1
                continue

            text_area = task.locator('textarea, input[type="text"], input[type="number"]').first
            if text_area.count() > 0 and text_area.is_visible():
                decision = question_handler(question_text, [], "text") or {}
                ans_txt = str(decision.get("text") or "").strip() or (
                    "Имею более 3 лет опыта в разработке на Python/FastAPI и AI/LLM-сервисах."
                )
                text_area.fill(ans_txt)
                page.wait_for_timeout(150)
                answered += 1
        return answered

    def _fill_cover_letter_and_submit(
        self,
        page: Page,
        cover_letter: str,
        *,
        answer_questions: bool = True,
        question_handler: Callable[[str, list[str], str], dict[str, Any]] | None = None,
    ) -> ApplyResult:
        # Check if employer questionnaire / questions are present
        if page.locator('[data-qa="task-body"]').count() > 0:
            if not answer_questions:
                return ApplyResult(status="skipped_test", message="Требуется ответить на вопросы работодателя")
            handler = question_handler or (
                lambda q, opts, kind: answer_question_heuristic(q, opts, kind, "")
            )
            self._answer_questionnaire(page, handler)

        hidden_warn = page.locator('[data-qa="hidden-resume-warning"]').first
        submit_popup = page.locator('[data-qa="vacancy-response-submit-popup"]').first
        if (
            hidden_warn.count() > 0
            and hidden_warn.is_visible()
            and submit_popup.count() > 0
            and submit_popup.is_disabled()
        ):
            return ApplyResult(status="error", message="Резюме скрыто от этого работодателя")

        letter_filled = self._ensure_letter_filled(page, cover_letter)

        submit_selectors = [
            '[data-qa="vacancy-response-submit-popup"]',
            '[data-qa="vacancy-response-letter-submit"]',
            'button[type="submit"]:has-text("Откликнуться")',
            'button:has-text("Отправить")',
        ]
        for sel in submit_selectors:
            btn = page.locator(sel).first
            if btn.count() > 0 and btn.is_visible() and not btn.is_disabled():
                captured: list[dict[str, object]] = []

                def _on_response(resp) -> None:
                    try:
                        req = resp.request
                        url_low = resp.url.lower()
                        if req.method.upper() == "POST" and (
                            "vacancy_response" in url_low or "negotiations" in url_low
                        ):
                            body = ""
                            try:
                                body = resp.text()[:400]
                            except Exception:  # noqa: BLE001
                                body = ""
                            captured.append({"status": resp.status, "url": resp.url, "body": body})
                    except Exception:  # noqa: BLE001
                        pass

                page.on("response", _on_response)
                try:
                    btn.click()
                    confirmed, fail_reason = self._verify_submission(page, captured, timeout_ms=5000)
                finally:
                    page.remove_listener("response", _on_response)

                if not confirmed and "captcha" in fail_reason.lower():
                    should_continue = self._wait_manual_intervention(
                        page,
                        "hh.ru запросил капчу при отправке отклика — пройдите её вручную в браузере",
                    )
                    if not should_continue:
                        return ApplyResult(
                            status="skipped_user",
                            message="Требуется прохождение капчи hh.ru вручную",
                        )
                    if self._is_already_applied(page):
                        confirmed = True
                    elif btn.count() > 0 and btn.is_visible() and not btn.is_disabled():
                        captured.clear()
                        page.on("response", _on_response)
                        try:
                            btn.click()
                            confirmed, fail_reason = self._verify_submission(page, captured, timeout_ms=5000)
                        finally:
                            page.remove_listener("response", _on_response)

                if not confirmed:
                    return ApplyResult(status="error", message=f"Отклик не принят hh.ru: {fail_reason}")

                if not letter_filled:
                    if self._ensure_letter_filled(page, cover_letter):
                        post_submit = page.locator('[data-qa="vacancy-response-letter-submit"]').first
                        if post_submit.count() > 0 and post_submit.is_visible() and not post_submit.is_disabled():
                            post_submit.click()
                            page.wait_for_timeout(1200)
                            return ApplyResult(status="applied", message="Отклик отправлен с сопроводительным письмом")
                    return ApplyResult(status="applied", message="Отклик отправлен (без поля письма)")
                return ApplyResult(status="applied", message="Отклик отправлен с сопроводительным письмом")

        # Some hh.ru vacancies apply immediately on button click without a popup
        if self._is_already_applied(page):
            if not letter_filled and self._ensure_letter_filled(page, cover_letter):
                post_submit = page.locator('[data-qa="vacancy-response-letter-submit"]').first
                if post_submit.count() > 0 and post_submit.is_visible() and not post_submit.is_disabled():
                    post_submit.click()
                    page.wait_for_timeout(1200)
                    return ApplyResult(status="applied", message="Отклик отправлен с сопроводительным письмом")
            return ApplyResult(status="applied", message="Отклик отправлен (мгновенный отклик)")

        return ApplyResult(status="error", message="Не удалось найти кнопку подтверждения отклика")

    def apply(
        self,
        vacancy_url: str,
        cover_letter: str,
        resume_title: str | None = None,
        resume_id: str | None = None,
        confirm_relocation: bool = True,
        answer_questions: bool = True,
        question_handler: Callable[[str, list[str], str], dict[str, Any]] | None = None,
    ) -> ApplyResult:
        page = self._open_context()
        try:
            page.goto(vacancy_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(1000)

            if self._is_captcha_or_login(page):
                should_continue = self._wait_manual_intervention(
                    page, "обнаружена капча или запрос авторизации"
                )
                if not should_continue:
                    return ApplyResult(status="skipped_user", message="Пропущено пользователем")
                page.goto(vacancy_url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(1000)

            if self._is_already_applied(page):
                return ApplyResult(status="skipped_already_applied", message="Вы уже откликнулись ранее")

            respond_btn = page.locator('[data-qa="vacancy-response-link-top"]').first
            if respond_btn.count() == 0 or not respond_btn.is_visible():
                respond_btn = page.locator('[data-qa="vacancy-response-link-bottom"]').first

            if respond_btn.count() == 0 or not respond_btn.is_visible():
                return ApplyResult(status="error", message="Кнопка «Откликнуться» не найдена на странице")

            respond_btn.click()
            self._wait_after_respond_click(page, include_relocation=True)

            relocation_btn = page.locator('[data-qa="relocation-warning-confirm"]').first
            if relocation_btn.count() > 0 and relocation_btn.is_visible():
                if not confirm_relocation:
                    return ApplyResult(
                        status="skipped_external",
                        message="Вакансия в другой стране (confirm_relocation=false)",
                    )
                relocation_btn.click()
                page.wait_for_timeout(300)
                self._wait_after_respond_click(page, include_relocation=False)

            if "hh.ru" not in page.url.lower():
                return ApplyResult(status="skipped_external", message=f"Внешний редирект: {page.url}")

            if self._is_captcha_or_login(page):
                should_continue = self._wait_manual_intervention(
                    page, "после нажатия «Откликнуться» появилась проверка/логин"
                )
                if not should_continue:
                    return ApplyResult(status="skipped_user", message="Пропущено пользователем")

            self._select_resume_if_needed(page, resume_title, resume_id)
            return self._fill_cover_letter_and_submit(
                page,
                cover_letter,
                answer_questions=answer_questions,
                question_handler=question_handler,
            )

        except PlaywrightTimeoutError as exc:
            return ApplyResult(status="error", message=f"Таймаут загрузки: {exc}")
        except Exception as exc:  # noqa: BLE001
            return ApplyResult(status="error", message=str(exc))
