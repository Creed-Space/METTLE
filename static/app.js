/**
 * METTLE - Web UI Application
 * Interactive quick-screening interface
 */

const API_BASE = '/api';
// A request that never settles would leave the page on its spinner.
const REQUEST_TIMEOUT_MS = 15000;
let resultPending = false;
let badgeCopyTimer = null;

// State
let state = {
    sessionId: null,
    sessionToken: null,
    currentChallenge: null,
    totalChallenges: 0,
    completedChallenges: 0,
    timerInterval: null,
    timerRaf: null,
};

// DOM Elements
const screens = {
    start: document.getElementById('start-screen'),
    challenge: document.getElementById('challenge-screen'),
    result: document.getElementById('result-screen'),
    error: document.getElementById('error-screen'),
};

const elements = {
    entityId: document.getElementById('entity-id'),
    difficulty: document.getElementById('difficulty'),
    difficultyLabel: document.getElementById('difficulty-label'),
    difficultyCards: document.querySelectorAll('.difficulty-card[data-difficulty]'),
    startBtn: document.getElementById('start-btn'),
    progressBar: document.getElementById('progress-bar'),
    progressFill: document.getElementById('progress-fill'),
    progressText: document.getElementById('progress-text'),
    timer: document.getElementById('timer'),
    timerFill: document.getElementById('timer-fill'),
    challengeCard: document.getElementById('challenge-card'),
    challengeType: document.getElementById('challenge-type'),
    challengePrompt: document.getElementById('challenge-prompt'),
    timeLimit: document.getElementById('time-limit'),
    answerInput: document.getElementById('answer-input'),
    submitBtn: document.getElementById('submit-btn'),
    cancelScreeningBtn: document.getElementById('cancel-screening-btn'),
    feedback: document.getElementById('feedback'),
    resultCard: document.querySelector('#result-screen .result-card'),
    resultIcon: document.getElementById('result-icon'),
    resultTitle: document.getElementById('result-title'),
    resultMessage: document.getElementById('result-message'),
    statPassed: document.getElementById('stat-passed'),
    statTotal: document.getElementById('stat-total'),
    statRate: document.getElementById('stat-rate'),
    badgeContainer: document.getElementById('badge-container'),
    badge: document.getElementById('badge'),
    copyBadgeBtn: document.getElementById('copy-badge-btn'),
    resultsDetail: document.getElementById('results-detail'),
    restartBtn: document.getElementById('restart-btn'),
    errorMessage: document.getElementById('error-message'),
    errorTitle: document.getElementById('error-title'),
    errorRestartBtn: document.getElementById('error-restart-btn'),
    checkSessionBtn: document.getElementById('check-session-btn'),
    retryResultBtn: document.getElementById('retry-result-btn'),
};

// Screen Management
function showScreen(screenName) {
    Object.values(screens).forEach(screen => screen.classList.remove('active'));
    screens[screenName].classList.add('active');
}

// Difficulty card sync
function syncDifficultyCards() {
    if (!elements.difficulty || !elements.difficultyCards.length) return;
    const current = elements.difficulty.value;
    elements.difficultyCards.forEach(card => {
        const selected = card.getAttribute('data-difficulty') === current;
        card.classList.toggle('is-selected', selected);
        card.setAttribute('aria-pressed', selected ? 'true' : 'false');
    });
}

// API Calls
async function apiCall(endpoint, method = 'GET', body = null) {
    const options = {
        method,
        cache: 'no-store',
        headers: {
            'Content-Type': 'application/json',
        },
    };
    if (state.sessionToken) {
        options.headers['X-Session-Token'] = state.sessionToken;
    }

    if (body) {
        options.body = JSON.stringify(body);
    }

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    options.signal = controller.signal;
    const late = `The METTLE server did not reply within ${REQUEST_TIMEOUT_MS / 1000} seconds.`;
    let response;
    let data = null;
    try {
        response = await fetch(`${API_BASE}${endpoint}`, options);
        try {
            data = await response.json();
        } catch {
            if (controller.signal.aborted) throw new Error(late);
            if (response.ok) throw new Error('The METTLE server sent a response this page could not read.');
        }
    } catch (error) {
        if (response) throw error;
        throw new Error(controller.signal.aborted
            ? late
            : 'Could not reach the METTLE server. Check your connection.');
    } finally {
        clearTimeout(timeout);
    }

    if (!response.ok) {
        // Handle various error response formats (FastAPI returns arrays for validation errors)
        let errorMessage = `The server returned an error (HTTP ${response.status}).`;
        if (data && typeof data === 'object') {
            if (typeof data.detail === 'string') {
                errorMessage = data.detail;
            } else if (Array.isArray(data.detail) && data.detail.length > 0) {
                const firstError = data.detail[0];
                errorMessage = firstError.msg || 'Validation error';
            } else if (data.error) {
                errorMessage = typeof data.error === 'string' ? data.error : 'Unknown error';
            } else if (data.message) {
                errorMessage = data.message;
            }
        }
        // Keep the HTTP status so the error screen can name the right next step.
        const error = new Error(errorMessage);
        error.status = response.status;
        throw error;
    }

    return data;
}

// Timer
function startTimer(timeLimitMs) {
    stopTimer();
    let lastDisplayed = '';
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const updateTimer = () => {
        const remaining = Math.max(0, state.deadline - performance.now());
        const ratio = timeLimitMs > 0 ? remaining / timeLimitMs : 0;
        const nextText = remaining <= 0 ? 'Time\u2019s up' : `${(remaining / 1000).toFixed(1)}s`;

        if (nextText !== lastDisplayed) {
            elements.timer.textContent = nextText;
            lastDisplayed = nextText;
        }

        const isDanger = remaining < timeLimitMs * 0.25;
        const isWarning = !isDanger && remaining < timeLimitMs * 0.5;
        elements.timer.classList.toggle('danger', isDanger);
        elements.timer.classList.toggle('warning', isWarning);

        if (elements.challengeCard) {
            elements.challengeCard.classList.toggle('is-danger', isDanger);
            elements.challengeCard.classList.toggle('is-warning', isWarning);
        }

        if (elements.timerFill) {
            elements.timerFill.style.transform = `scaleX(${ratio.toFixed(4)})`;
            elements.timerFill.classList.toggle('danger', isDanger);
            elements.timerFill.classList.toggle('warning', isWarning);
        }

        if (remaining <= 0) {
            stopTimer();
            elements.timeLimit.textContent = 'Over the limit. Submit to record a miss and continue.';
            return;
        }

        if (!reducedMotion && typeof window.requestAnimationFrame === 'function') {
            state.timerRaf = window.requestAnimationFrame(updateTimer);
        }
    };

    if (reducedMotion || typeof window.requestAnimationFrame !== 'function') {
        state.timerInterval = setInterval(updateTimer, 100);
    }
    updateTimer();
}

function stopTimer() {
    if (state.timerInterval) {
        clearInterval(state.timerInterval);
        state.timerInterval = null;
    }
    if (state.timerRaf) {
        window.cancelAnimationFrame(state.timerRaf);
        state.timerRaf = null;
    }
}

// Progress
function updateProgress() {
    const progress = state.totalChallenges > 0
        ? (state.completedChallenges / state.totalChallenges) * 100
        : 0;
    elements.progressFill.style.transform = `scaleX(${progress / 100})`;
    const visibleChallenge = Math.min(
        state.completedChallenges + 1,
        state.totalChallenges,
    );
    elements.progressText.textContent = `Challenge ${visibleChallenge} of ${state.totalChallenges}`;
    elements.progressBar.style.setProperty('--total', state.totalChallenges);
    elements.progressBar.setAttribute('aria-valuemax', String(state.totalChallenges));
    elements.progressBar.setAttribute('aria-valuenow', String(state.completedChallenges));
}

// Challenge Display
function displayChallenge(challenge, remainingMs, previousFeedback = null) {
    // Remaining time is a server snapshot. A status read cannot extend an existing window.
    const remaining = remainingMs ?? challenge.time_limit_ms;
    const deadline = performance.now() + Math.min(remaining, challenge.time_limit_ms);
    const same = state.currentChallenge?.id === challenge.id;
    state.deadline = same ? Math.min(state.deadline, deadline) : deadline;
    state.currentChallenge = challenge;

    // Format challenge type for display
    const typeDisplay = challenge.type.replace(/_/g, ' ');
    elements.challengeType.textContent = typeDisplay;

    // Display prompt
    elements.challengePrompt.textContent = challenge.prompt;

    // Display time limit
    const seconds = (challenge.time_limit_ms / 1000).toFixed(1);
    elements.timeLimit.textContent = `Limit ${seconds}s · Approximate countdown`;

    // Start every timed task in view, without spending its budget on a smooth scroll.
    if (!same) elements.answerInput.value = '';
    window.scrollTo({ top: 0, behavior: 'instant' });
    elements.answerInput.focus({ preventScroll: true });
    elements.answerInput.scrollIntoView({ block: 'nearest', behavior: 'instant' });

    if (previousFeedback) {
        showFeedback(previousFeedback.passed, previousFeedback.message);
    } else {
        elements.feedback.classList.add('hidden');
    }

    // Start timer
    startTimer(challenge.time_limit_ms);

    // Enable submit button
    elements.submitBtn.disabled = false;
    elements.submitBtn.classList.remove('loading');
}

// Feedback Display
function showFeedback(passed, message) {
    elements.feedback.textContent = message;
    elements.feedback.className = `feedback ${passed ? 'success' : 'error'}`;
}

// Show times in seconds, the unit the live timer and time limit already use
function formatSeconds(ms, digits) {
    return `${(ms / 1000).toFixed(digits)}s`;
}

function missReason(result) {
    const flags = result.details || {};
    if (flags.error === 'Challenge expired') return 'Challenge expired';
    if (flags.time_ok !== false) return 'Incorrect answer';
    const incorrect = flags.correct_answer === false || flags.instruction_followed === false
        || flags.factual_correct === false || flags.semantically_consistent === false
        || flags.natural_variation === false || flags.error;
    return incorrect ? 'Incorrect answer and over the time limit' : 'Over the time limit';
}

// Create a result item element safely using DOM methods
function createResultItem(result) {
    const item = document.createElement('div');
    item.className = 'result-item';

    const typeSpan = document.createElement('span');
    typeSpan.className = 'type';
    typeSpan.textContent = result.challenge_type.replace(/_/g, ' ');

    const timeSpan = document.createElement('span');
    timeSpan.className = 'time';
    timeSpan.textContent = `${result.response_time_ms} ms / ${result.time_limit_ms} ms`;

    const statusSpan = document.createElement('span');
    statusSpan.className = `status ${result.passed ? 'pass' : 'fail'}`;
    statusSpan.textContent = result.passed ? 'PASS' : 'FAIL';

    const bar = document.createElement('div');
    bar.className = 'result-bar';
    bar.setAttribute('aria-hidden', 'true');
    const fill = document.createElement('span');
    fill.className = `result-bar-fill${result.passed ? '' : ' is-fail'}`;
    const utilization = result.time_limit_ms > 0
        ? Math.min(1, Math.max(0.04, result.response_time_ms / result.time_limit_ms))
        : 1;
    fill.style.transform = `scaleX(${utilization.toFixed(4)})`;
    bar.appendChild(fill);

    item.appendChild(typeSpan);
    item.appendChild(timeSpan);
    item.appendChild(statusSpan);
    if (!result.passed) {
        const reason = document.createElement('span');
        reason.className = 'miss-reason';
        reason.textContent = missReason(result);
        item.appendChild(reason);
    }
    item.appendChild(bar);

    return item;
}

/**
 * Set the result icon using safe DOM methods (no innerHTML).
 * Creates a Font Awesome <i> element and replaces the container's children.
 */
function setResultIcon(iconClass) {
    const icon = document.createElement('i');
    icon.className = iconClass;
    icon.setAttribute('aria-hidden', 'true');
    elements.resultIcon.replaceChildren(icon);
}

// Result Display
function displayResult(result) {
    stopTimer();
    resultPending = false;
    elements.retryResultBtn.classList.add('hidden');
    elements.submitBtn.disabled = false;
    elements.submitBtn.classList.remove('loading');

    // Icon and title (using safe DOM methods)
    elements.resultIcon.classList.toggle('is-fail', !result.verified);
    if (elements.resultCard) {
        elements.resultCard.classList.toggle('is-fail', !result.verified);
    }
    if (result.verified) {
        setResultIcon('fa-solid fa-circle-check');
        elements.resultTitle.textContent = 'Screening Passed';
        const tierName = result.tier
            ? result.tier.charAt(0).toUpperCase() + result.tier.slice(1)
            : null;
        const noBadgeNote = result.badge
            ? ''
            : ' No signed badge was issued for this session.';
        elements.resultMessage.textContent = `Reverse CAPTCHA passed${tierName ? ` at ${tierName} tier` : ''}. `
            + `This result does not establish identity, who or what answered, or trustworthiness.${noBadgeNote}`;
    } else {
        setResultIcon('fa-solid fa-circle-xmark');
        elements.resultTitle.textContent = 'Screening Not Passed';
        elements.resultMessage.textContent = 'A pass needs at least 80% of challenges: all 3 in Basic, or 4 of 5 in Full. '
            + 'One session is a small sample, and this result does not establish who or what answered.';
    }

    // Stats
    elements.statPassed.textContent = result.passed;
    elements.statTotal.textContent = result.total;
    elements.statRate.textContent = `${Math.round(result.pass_rate * 100)}%`;

    if (result.badge) {
        elements.badge.textContent = result.badge;
        elements.badgeContainer.classList.remove('hidden');
    } else {
        elements.badge.textContent = '';
        elements.badgeContainer.classList.add('hidden');
    }

    // Detailed results - using safe DOM methods
    elements.resultsDetail.replaceChildren();
    result.results.forEach(r => {
        elements.resultsDetail.appendChild(createResultItem(r));
    });

    showScreen('result');
    window.scrollTo({
        top: 0,
        behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches
            ? 'auto'
            : 'smooth',
    });
    elements.resultTitle.focus();
}

// Error copy: say what happened, then what the respondent can do next.
// Only this page knows which step failed (start, answer, or result), so the
// next step is chosen here. The server's own detail stays visible.
function describeError(phase, error) {
    const detail = error instanceof Error ? error.message : String(error);
    const status = error instanceof Error ? error.status : undefined;
    // The server may end its detail with generic advice; this page names a
    // phase-specific next step instead, so drop that trailing clause.
    const reason = detail.replace(/;\s*(?:try again|retry|wait)\b[^;]*$/i, '');
    const happened = /[.!?]$/.test(reason) ? reason : `${reason}.`;
    const title = status === 429 ? 'Limit reached'
        : status === 503 ? 'Temporarily unavailable'
        : 'Something went wrong';
    let nextStep;

    if (status === 401 || status === 403) {
        nextStep = 'This page lost track of its session. Start over to begin a new session.';
    } else if (phase === 'check' || phase === 'answer') {
        if (status === 404 || status === 410) {
            nextStep = 'This session is no longer available. Start over to begin a new session.';
        } else if (status === 409 || status === 429 || phase === 'check') {
            nextStep = 'Your answer is still unconfirmed. Wait a moment, then select Check session.';
        } else {
            nextStep = 'Select Check session to see whether your answer was recorded before sending it again.';
        }
    } else if (status === 429) {
        nextStep = detail.startsWith('Daily limit reached')
            ? (detail.includes('00:00 UTC')
                ? 'Try again after that.'
                : 'The limit resets at 00:00 UTC; try again after that.')
            : phase === 'result'
                ? 'Wait a minute, then select Retry Result.'
                : 'Wait a minute, then start over.';
    } else if (phase === 'result') {
        if (status === 404 || status === 410) {
            nextStep = 'This session has expired. Start over to begin a new session.';
        } else if (status === undefined || status === 409 || status === 503) {
            nextStep = 'Your answers are recorded, but the result could not be loaded. Select Retry Result.';
        } else {
            nextStep = 'Select Retry Result, or start over to begin a new session.';
        }
    } else {
        nextStep = status === 503
            ? 'METTLE cannot start a session right now. Wait a minute, then start over.'
            : 'Start over to try again.';
    }

    return { title, message: `${happened} ${nextStep}` };
}

// Error Display
function showError(phase, error) {
    stopTimer();
    const { title, message } = describeError(phase, error);
    console.error('[METTLE]', message);
    const checking = (phase === 'answer' || phase === 'check')
        && ![401, 403, 404, 410].includes(error.status);
    elements.checkSessionBtn.classList.toggle('hidden', !checking);
    elements.errorTitle.textContent = checking ? 'Answer pending' : title;
    elements.errorMessage.textContent = message;
    elements.retryResultBtn.classList.toggle('hidden', !resultPending);
    showScreen('error');
    window.scrollTo({ top: 0, behavior: 'auto' });
    elements.errorTitle.focus();
}

// Event Handlers
async function handleStart() {
    if (elements.startBtn.disabled) return;
    document.getElementById('practice').open = false;
    resultPending = false;
    state.sessionId = null;
    state.sessionToken = null;
    const entityId = elements.entityId.value.trim() || null;
    const difficulty = elements.difficulty.value;

    elements.startBtn.disabled = true;
    elements.startBtn.classList.add('loading');

    try {
        const data = await apiCall('/session/start', 'POST', {
            difficulty,
            entity_id: entityId,
        });

        state.sessionId = data.session_id;
        state.sessionToken = data.session_token;
        state.totalChallenges = data.total_challenges;
        state.completedChallenges = 0;

        updateProgress();
        showScreen('challenge');
        displayChallenge(data.current_challenge, data.remaining_ms);

    } catch (error) {
        showError('start', error);
    } finally {
        elements.startBtn.disabled = false;
        elements.startBtn.classList.remove('loading');
    }
}

async function handleSubmit() {
    if (!state.currentChallenge || !state.sessionId || elements.submitBtn.disabled) return;

    const answer = elements.answerInput.value;
    if (Array.from(answer).length > 1024) {
        showFeedback(false, 'Shorten your answer to 1,024 characters or fewer.');
        elements.answerInput.focus();
        return;
    }
    // Restart replaces the state object. Late responses belong to the old run.
    const run = state;

    elements.submitBtn.disabled = true;
    elements.submitBtn.classList.add('loading');
    stopTimer();

    let advanced = false;
    try {
        const data = await apiCall('/session/answer', 'POST', {
            session_id: state.sessionId,
            challenge_id: state.currentChallenge.id,
            answer,
        });
        if (state !== run) return;

        const result = data.result;
        if (!result || (data.session_complete !== true && !data.next_challenge?.id)) {
            throw new Error('The server sent an incomplete reply.');
        }
        const message = result.passed
            ? `Previous answer: correct (${formatSeconds(result.response_time_ms, 2)}).`
            : `Previous answer: ${missReason(result).toLowerCase()}.`;

        state.completedChallenges++;
        updateProgress();

        if (data.session_complete) {
            showFeedback(result.passed, message);
            resultPending = true;
            await handleRetryResult();
        } else {
            // The server starts the next challenge timer with this response. Render it
            // immediately so client-side feedback never consumes the participant's time.
            advanced = true;
            displayChallenge(data.next_challenge, data.remaining_ms, { passed: result.passed, message });
        }

    } catch (error) {
        if (state === run) showError('answer', error);
    } finally {
        if (state === run && !advanced) {
            elements.submitBtn.disabled = false;
            elements.submitBtn.classList.remove('loading');
        }
    }
}

async function handleCheckSession() {
    const run = state;
    const button = elements.checkSessionBtn;
    if (!run.sessionId || button.disabled || button.classList.contains('hidden')) return;
    button.disabled = true;
    button.classList.add('loading');
    try {
        const data = await apiCall(`/session/${encodeURIComponent(run.sessionId)}`);
        if (state !== run) return;
        if (data.status === 'completed') {
            displayResult(data.result);
            return;
        }
        if (data.status !== 'in_progress' || !data.current_challenge?.id) {
            throw new Error('Session status unavailable.');
        }
        const same = data.current_challenge.id === run.currentChallenge.id;
        run.completedChallenges = data.completed_challenges;
        updateProgress();
        showScreen('challenge');
        displayChallenge(data.current_challenge, data.remaining_ms, {
            passed: !same,
            message: same ? 'This challenge is still waiting for an answer. Submit when ready.'
                : 'The server recorded your answer. Continue with this challenge.',
        });
    } catch (error) {
        if (state === run) showError('check', error);
    } finally {
        if (state === run) {
            button.disabled = false;
            button.classList.remove('loading');
        }
    }
}

async function handleRetryResult() {
    if (!resultPending || elements.retryResultBtn.disabled) return;
    const run = state;
    elements.retryResultBtn.disabled = true;
    elements.retryResultBtn.classList.add('loading');
    try {
        const result = await apiCall(`/session/${run.sessionId}/result`);
        if (state === run) displayResult(result);
    } catch (error) {
        if (state !== run) return;
        // Retrying cannot recover a session that is gone or no longer this page's.
        if (error instanceof Error && [401, 403, 404, 410].includes(error.status)) {
            resultPending = false;
        }
        showError('result', error);
    } finally {
        if (state === run) resetResultButtons();
    }
}

function resetResultButtons() {
    elements.retryResultBtn.disabled = false;
    elements.retryResultBtn.classList.remove('loading');
}

function handleRestart() {
    stopTimer();
    resultPending = false;
    if (badgeCopyTimer) {
        window.clearTimeout(badgeCopyTimer);
        badgeCopyTimer = null;
    }
    elements.retryResultBtn.classList.add('hidden');
    resetResultButtons();
    elements.checkSessionBtn.classList.add('hidden');
    elements.checkSessionBtn.disabled = false;
    elements.checkSessionBtn.classList.remove('loading');
    // Reset state
    state = {
        sessionId: null,
        sessionToken: null,
        currentChallenge: null,
        totalChallenges: 0,
        completedChallenges: 0,
        timerInterval: null,
        timerRaf: null,
    };

    elements.answerInput.value = '';
    elements.submitBtn.disabled = false;
    elements.submitBtn.classList.remove('loading');
    elements.feedback.classList.add('hidden');
    elements.badge.textContent = '';
    elements.badgeContainer.classList.add('hidden');
    elements.resultsDetail.replaceChildren();
    elements.resultIcon.classList.remove('is-fail');
    if (elements.resultCard) {
        elements.resultCard.classList.remove('is-fail');
    }
    elements.progressFill.style.transform = 'scaleX(0)';
    elements.progressBar.setAttribute('aria-valuenow', '0');
    elements.timer.classList.remove('warning', 'danger');
    if (elements.challengeCard) {
        elements.challengeCard.classList.remove('is-warning', 'is-danger');
    }
    if (elements.timerFill) {
        elements.timerFill.style.transform = 'scaleX(1)';
        elements.timerFill.classList.remove('warning', 'danger');
    }
    if (elements.copyBadgeBtn) {
        elements.copyBadgeBtn.textContent = 'Copy Badge';
        elements.copyBadgeBtn.classList.remove('copied');
    }
    showScreen('start');
    elements.entityId.focus();
}

// Event Listeners: only bind if verification UI is present on this page
if (elements.startBtn) {
    // The example never creates a session or shares input with the timed screening.
    const practice = document.getElementById('practice');
    const example = document.getElementById('practice-answer');
    const explanation = document.getElementById('practice-feedback');
    function checkExample() {
        const answer = example.value;
        explanation.textContent = answer === 'MET'
            ? 'Correct. M for moss, E for ember, T for tide.'
            : answer.toUpperCase().replace(/\s/g, '') === 'MET'
                ? 'You have the right letters. Try capitals with no spaces.'
                : 'Try again. Start with M for moss, then add the initials of ember and tide.';
        if (answer !== 'MET') {
            example.focus();
            example.select();
        }
    }
    document.getElementById('practice-check').addEventListener('click', checkExample);
    example.addEventListener('keydown', event => {
        if (event.key === 'Enter' && !event.repeat && !event.isComposing) checkExample();
    });
    example.addEventListener('input', () => { explanation.textContent = ''; });
    practice.addEventListener('toggle', () => {
        if (practice.open) {
            if (practice.getBoundingClientRect().bottom > window.innerHeight) {
                practice.querySelector('summary').scrollIntoView({ block: 'start', behavior: 'instant' });
            }
            return;
        }
        example.value = '';
        explanation.textContent = '';
    });

    elements.startBtn.addEventListener('click', handleStart);
    elements.submitBtn.addEventListener('click', handleSubmit);
    elements.restartBtn.addEventListener('click', handleRestart);
    elements.errorRestartBtn.addEventListener('click', handleRestart);
    elements.checkSessionBtn.addEventListener('click', handleCheckSession);
    elements.retryResultBtn.addEventListener('click', handleRetryResult);
    if (elements.cancelScreeningBtn) {
        elements.cancelScreeningBtn.addEventListener('click', handleRestart);
    }

    if (elements.difficulty && elements.difficultyCards.length) {
        elements.difficulty.hidden = true;
        if (elements.difficultyLabel) {
            elements.difficultyLabel.removeAttribute('for');
        }
        elements.difficulty.addEventListener('change', syncDifficultyCards);
        elements.difficultyCards.forEach(card => {
            card.addEventListener('click', () => {
                const value = card.getAttribute('data-difficulty');
                if (value) {
                    elements.difficulty.value = value;
                    syncDifficultyCards();
                }
            });
        });
        syncDifficultyCards();
    }

    if (elements.copyBadgeBtn) {
        elements.copyBadgeBtn.addEventListener('click', async () => {
            const run = state;
            const token = elements.badge.textContent || '';
            if (!token) return;
            try {
                if (typeof window.mettleCopyText === 'function') {
                    await window.mettleCopyText(token);
                } else {
                    await navigator.clipboard.writeText(token);
                }
                if (state !== run) return;
                elements.copyBadgeBtn.textContent = 'Copied';
                elements.copyBadgeBtn.classList.add('copied');
                if (typeof window.mettleAnnounce === 'function') {
                    window.mettleAnnounce('Signed badge copied to clipboard');
                }
            } catch {
                if (state !== run) return;
                elements.copyBadgeBtn.textContent = 'Copy failed';
                elements.copyBadgeBtn.classList.remove('copied');
                if (typeof window.mettleAnnounce === 'function') {
                    window.mettleAnnounce('Could not copy badge to clipboard');
                }
            }
            if (badgeCopyTimer) window.clearTimeout(badgeCopyTimer);
            badgeCopyTimer = window.setTimeout(() => {
                elements.copyBadgeBtn.textContent = 'Copy Badge';
                elements.copyBadgeBtn.classList.remove('copied');
                badgeCopyTimer = null;
            }, 2000);
        });
    }

    // Allow Enter key to submit answer
    elements.answerInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.repeat && !e.isComposing && !elements.submitBtn.disabled) {
            handleSubmit();
        }
    });

    // Allow Enter on start screen
    elements.entityId.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.repeat && !e.isComposing) {
            handleStart();
        }
    });

    // Initialize
    document.getElementById('screening-fallback').hidden = true;
    showScreen('start');
}
