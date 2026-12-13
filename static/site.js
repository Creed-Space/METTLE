/**
 * METTLE - Shared Site Behavior
 * Header scroll state, mobile menu, scroll reveal, explainer video, hero typewriter,
 * suite filter, docs scroll-spy, language tabs, section permalinks, reading progress,
 * screen-reader announcer, and shared clipboard copy controls.
 */
(function () {
    'use strict';

    document.documentElement.classList.add('js-site');

    var liveRegion = null;
    function announce(message) {
        if (!message) return;
        if (!liveRegion) {
            liveRegion = document.createElement('div');
            liveRegion.className = 'sr-only';
            liveRegion.setAttribute('role', 'status');
            liveRegion.setAttribute('aria-live', 'polite');
            liveRegion.setAttribute('aria-atomic', 'true');
            document.body.appendChild(liveRegion);
        }
        liveRegion.textContent = '';
        window.setTimeout(function () {
            liveRegion.textContent = message;
        }, 20);
    }

    function copyText(text) {
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
            return navigator.clipboard.writeText(text);
        }
        return new Promise(function (resolve, reject) {
            var area = document.createElement('textarea');
            area.value = text;
            area.className = 'sr-only';
            area.setAttribute('readonly', '');
            document.body.appendChild(area);
            area.select();
            try {
                var ok = document.execCommand('copy');
                if (ok) {
                    resolve();
                } else {
                    reject(new Error('Clipboard copy failed'));
                }
            } catch (err) {
                reject(err);
            } finally {
                document.body.removeChild(area);
            }
        });
    }

    // Shared helpers so page-specific scripts (e.g. app.js) avoid duplicating fallback logic.
    window.mettleCopyText = copyText;
    window.mettleAnnounce = announce;

    // Strip leading "$ " shell prompts when copying terminal snippets so pasted commands run cleanly.
    function cleanShellSnippet(raw) {
        var lines = (raw || '').split('\n');
        var allPrompted = lines.length > 0 && lines.every(function (line) {
            var trimmed = line.trim();
            return trimmed === '' || trimmed.indexOf('$ ') === 0;
        });
        if (!allPrompted) return raw || '';
        return lines.map(function (line) {
            return line.replace(/^\s*\$\s/, '');
        }).join('\n');
    }

    function bindCopyFeedback(btn, getText, defaultLabel, announceLabel) {
        var resetTimer = null;
        btn.addEventListener('click', function () {
            copyText(getText()).then(function () {
                btn.textContent = 'Copied';
                btn.classList.add('copied');
                announce((announceLabel || 'Content') + ' copied to clipboard');
                if (resetTimer) window.clearTimeout(resetTimer);
                resetTimer = window.setTimeout(function () {
                    btn.textContent = defaultLabel;
                    btn.classList.remove('copied');
                }, 2000);
            }).catch(function () {
                btn.textContent = 'Copy failed';
                btn.classList.remove('copied');
                announce('Could not copy to clipboard');
                if (resetTimer) window.clearTimeout(resetTimer);
                resetTimer = window.setTimeout(function () {
                    btn.textContent = defaultLabel;
                }, 2000);
            });
        });
    }

    // Scroll-aware header (throttled via requestAnimationFrame)
    (function initHeaderScroll() {
        var header = document.getElementById('mettle-header');
        if (!header) return;
        var ticking = false;
        function syncHeader() {
            ticking = false;
            header.classList.toggle('scrolled', window.scrollY > 10);
        }
        window.addEventListener('scroll', function () {
            if (!ticking) {
                ticking = true;
                window.requestAnimationFrame(syncHeader);
            }
        }, { passive: true });
        syncHeader();
    })();

    // Accessible mobile menu toggle (closes on link click, Escape, outside click, or desktop resize)
    (function initMobileMenu() {
        var header = document.getElementById('mettle-header');
        var btn = document.getElementById('mobile-menu-btn');
        var nav = document.getElementById('mettle-mobile-nav');
        var hamburger = document.getElementById('hamburger');
        if (!btn || !nav) return;

        function closeMenu(returnFocus) {
            nav.hidden = true;
            btn.setAttribute('aria-expanded', 'false');
            btn.setAttribute('aria-label', 'Open menu');
            if (hamburger) hamburger.classList.remove('open');
            if (returnFocus) btn.focus();
        }

        btn.addEventListener('click', function () {
            if (nav.hidden === false) {
                closeMenu(false);
            } else {
                nav.hidden = false;
                btn.setAttribute('aria-expanded', 'true');
                btn.setAttribute('aria-label', 'Close menu');
                if (hamburger) hamburger.classList.add('open');
            }
        });

        nav.querySelectorAll('a').forEach(function (link) {
            link.addEventListener('click', function () { closeMenu(false); });
        });

        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' && !nav.hidden) closeMenu(true);
        });

        function closeOutside(e) {
            if (!nav.hidden && header && !header.contains(e.target)) {
                closeMenu(false);
            }
        }
        document.addEventListener('click', closeOutside);
        document.addEventListener('focusin', closeOutside);

        var desktopMq = window.matchMedia('(min-width: 769px)');
        if (desktopMq && typeof desktopMq.addEventListener === 'function') {
            desktopMq.addEventListener('change', function (e) {
                if (e.matches && !nav.hidden) closeMenu(false);
            });
        }
    })();

    // Progressive scroll reveal (low threshold so tall sections reveal cleanly on short screens)
    (function initScrollReveal() {
        var revealElements = document.querySelectorAll('.scroll-reveal');
        if (!revealElements.length) return;

        var prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (prefersReducedMotion || typeof IntersectionObserver === 'undefined') {
            revealElements.forEach(function (el) { el.classList.add('visible'); });
            return;
        }

        document.documentElement.classList.add('js-reveal');
        var observer = new IntersectionObserver(function (entries) {
            entries.forEach(function (entry) {
                if (entry.isIntersecting) {
                    entry.target.classList.add('visible');
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.01, rootMargin: '0px 0px -16px 0px' });

        revealElements.forEach(function (el) { observer.observe(el); });
    })();

    // Explainer video: native controls stay available without JS; overlay replaces them when enhanced
    (function initExplainerVideo() {
        var video = document.getElementById('explainer-video');
        var overlay = document.getElementById('explainer-overlay');
        if (!video || !overlay) return;

        video.controls = false;
        overlay.addEventListener('click', function () {
            overlay.classList.add('hidden');
            video.controls = true;
            video.focus();
            video.play().catch(function () { video.focus(); });
        });
    })();

    // Hero typewriter effect (starts seeded with line 0; pauses when tab hidden or off-screen)
    (function initTypewriter() {
        var container = document.getElementById('hero-typewriter');
        if (!container) return;
        var textEl = container.querySelector('.typewriter-text');
        if (!textEl) return;

        var lines = [
            'an inverse Turing test',
            'fast answers. consistent reasoning.',
            '12 suites \u00b7 30+ challenge types',
            'a pass can earn a signed badge.',
        ];

        textEl.textContent = lines[0];
        if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
            return;
        }

        var lineIndex = 0;
        var charIndex = lines[0].length;
        var isDeleting = true;
        var timerId = null;
        var inViewport = true;
        var pausedByUser = false;
        var pause = container.querySelector('button');

        function schedule(delay) {
            if (timerId !== null) window.clearTimeout(timerId);
            if (document.hidden || !inViewport || pausedByUser) {
                timerId = null;
                return;
            }
            timerId = window.setTimeout(tick, delay);
        }

        function tick() {
            timerId = null;
            if (document.hidden || !inViewport || pausedByUser) return;
            var currentLine = lines[lineIndex];
            if (!isDeleting) {
                charIndex++;
                textEl.textContent = currentLine.substring(0, charIndex);
                if (charIndex >= currentLine.length) {
                    isDeleting = true;
                    schedule(2400);
                    return;
                }
                schedule(35);
            } else {
                charIndex--;
                textEl.textContent = currentLine.substring(0, charIndex);
                if (charIndex <= 0) {
                    isDeleting = false;
                    lineIndex = (lineIndex + 1) % lines.length;
                    schedule(140);
                    return;
                }
                schedule(18);
            }
        }

        function maybeResume() {
            if (!document.hidden && inViewport && !pausedByUser && timerId === null) {
                schedule(400);
            }
        }

        pause.hidden = false;
        pause.addEventListener('click', function () {
            pausedByUser = !pausedByUser;
            pause.setAttribute('aria-label', pausedByUser ? 'Resume rotating text' : 'Pause rotating text');
            container.classList.toggle('is-paused', pausedByUser);
            if (pausedByUser) {
                window.clearTimeout(timerId);
                timerId = null;
                textEl.textContent = lines[lineIndex];
                charIndex = lines[lineIndex].length;
                isDeleting = true;
            } else {
                maybeResume();
            }
        });

        document.addEventListener('visibilitychange', function () {
            if (document.hidden && timerId !== null) {
                window.clearTimeout(timerId);
                timerId = null;
            } else {
                maybeResume();
            }
        });

        if (typeof IntersectionObserver !== 'undefined') {
            var visObserver = new IntersectionObserver(function (entries) {
                inViewport = entries[0] ? entries[0].isIntersecting : true;
                if (!inViewport && timerId !== null) {
                    window.clearTimeout(timerId);
                    timerId = null;
                } else {
                    maybeResume();
                }
            }, { threshold: 0 });
            visObserver.observe(container);
        }

        // Keep the opening phrase steady until the dial has settled.
        schedule(4800);
    })();

    // Open the transcript when following its link, even if it was closed by hand.
    var transcript = document.getElementById('transcript');
    if (transcript) {
        if (location.hash === '#transcript') transcript.open = true;
        document.querySelector('.transcript-jump').addEventListener('click', function () {
            transcript.open = true;
        });
    }

    // Native disclosures stay readable with scripting off. Filtering preserves open rows.
    (function initSuiteFilter() {
        var expand = document.querySelector('.suite-expand');
        var statusEl = document.getElementById('suite-filter-status');
        var buttons = document.querySelectorAll('[data-suite-filter]');
        var slots = Array.from(document.querySelectorAll('.suite-slot[data-suite-category]'));
        if (!buttons.length || !slots.length || !expand) return;

        function allExpanded() {
            return slots.every(function (slot) { return slot.hidden || slot.open; });
        }

        function syncExpand() {
            expand.textContent = allExpanded() ? 'Collapse all' : 'Expand all';
        }

        expand.hidden = false;
        expand.addEventListener('click', function () {
            var open = !allExpanded();
            slots.forEach(function (slot) { if (!slot.hidden) slot.open = open; });
            syncExpand();
        });
        slots.forEach(function (slot) { slot.addEventListener('toggle', syncExpand); });
        syncExpand();

        var closedBeforePrint = [];
        window.addEventListener('beforeprint', function () {
            closedBeforePrint = Array.from(document.querySelectorAll('main details:not([open])'));
            closedBeforePrint.forEach(function (item) { item.open = true; });
        });
        window.addEventListener('afterprint', function () {
            closedBeforePrint.forEach(function (item) { item.open = false; });
        });

        var filterLabels = {
            all: 'Showing all 12 experimental suites',
            eligible: 'Showing 6 eligible suites. Suites 1 through 5 earn Bronze. Suite 10 cannot raise the current tier.',
            'self-report': 'Showing 5 self-report suites (not credential-eligible under current policy)',
            supplemental: 'Showing 1 supplemental opt-in suite (Suite 12: LLM-Dynamic)',
        };

        buttons.forEach(function (btn) {
            btn.addEventListener('click', function () {
                var filter = btn.getAttribute('data-suite-filter') || 'all';
                buttons.forEach(function (other) {
                    var active = other === btn;
                    other.classList.toggle('is-active', active);
                    other.setAttribute('aria-pressed', active ? 'true' : 'false');
                });
                slots.forEach(function (slot) {
                    var show = filter === 'all' || slot.getAttribute('data-suite-category') === filter;
                    slot.hidden = !show;
                });
                syncExpand();
                if (statusEl) statusEl.textContent = filterLabels[filter];
            });
        });
    })();

    // Declarative copy buttons (e.g. CLI terminal card on landing page)
    (function initDataCopyButtons() {
        document.querySelectorAll('[data-copy-target]').forEach(function (btn) {
            var targetId = btn.getAttribute('data-copy-target');
            var targetEl = targetId ? document.getElementById(targetId) : null;
            if (!targetEl) return;
            bindCopyFeedback(btn, function () {
                return cleanShellSnippet(targetEl.textContent || '');
            }, 'Copy', 'CLI command');
        });
    })();

    // Mobile collapsible TOC drawer on /guide (desktop stays permanently expanded)
    (function initMobileDocsToc() {
        var sidebar = document.getElementById('toc-sidebar');
        var toggle = document.getElementById('toc-mobile-toggle');
        if (!sidebar || !toggle) return;
        var iconEl = toggle.querySelector('.toc-mobile-toggle-icon');

        document.documentElement.classList.add('js-toc-collapsible');

        function setOpen(open, returnFocus) {
            sidebar.classList.toggle('is-open', open);
            toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
            if (iconEl) iconEl.textContent = open ? '\u2212' : '+';
            if (!open && returnFocus) toggle.focus();
        }

        toggle.addEventListener('click', function () {
            setOpen(!sidebar.classList.contains('is-open'), false);
        });

        sidebar.querySelectorAll('.toc-item').forEach(function (link) {
            link.addEventListener('click', function () { setOpen(false, false); });
        });

        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' && sidebar.classList.contains('is-open')) {
                setOpen(false, true);
            }
        });

        document.addEventListener('click', function (e) {
            if (sidebar.classList.contains('is-open') && !sidebar.contains(e.target)) {
                setOpen(false, false);
            }
        });

        var desktopMq = window.matchMedia('(min-width: 769px)');
        if (desktopMq && typeof desktopMq.addEventListener === 'function') {
            desktopMq.addEventListener('change', function (e) {
                if (e.matches && sidebar.classList.contains('is-open')) setOpen(false, false);
            });
        }
    })();

    // Docs TOC scroll-spy with rAF throttling, aria-current="location", and active-link auto-scroll
    (function initDocsScrollSpy() {
        var tocItems = document.querySelectorAll('.toc-item');
        var tocSidebar = document.querySelector('.toc-sidebar');
        var mobileCurrent = document.getElementById('toc-mobile-current');
        if (!tocItems.length) return;

        var sections = document.querySelectorAll('.docs-section[id]');
        if (!sections.length) return;

        var lastCurrent = null;
        var ticking = false;
        function updateActive() {
            ticking = false;
            var current = sections[0].id;
            for (var i = sections.length - 1; i >= 0; i--) {
                if (sections[i].getBoundingClientRect().top <= 160) {
                    current = sections[i].id;
                    break;
                }
            }
            if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 1) {
                current = sections[sections.length - 1].id;
            }
            if (current === lastCurrent) return;
            lastCurrent = current;

            tocItems.forEach(function (item) {
                var isCurrent = item.getAttribute('href') === '#' + current;
                item.classList.toggle('active', isCurrent);
                if (isCurrent) {
                    item.setAttribute('aria-current', 'location');
                    if (mobileCurrent) {
                        var labelSpan = item.querySelector('span');
                        mobileCurrent.textContent = (labelSpan ? labelSpan.textContent : item.textContent || '').trim();
                    }
                    if (tocSidebar && tocSidebar.scrollHeight > tocSidebar.clientHeight) {
                        var itemRect = item.getBoundingClientRect();
                        var boxRect = tocSidebar.getBoundingClientRect();
                        if (itemRect.top < boxRect.top + 16 || itemRect.bottom > boxRect.bottom - 16) {
                            tocSidebar.scrollTop += itemRect.top - boxRect.top - 24;
                        }
                    }
                } else {
                    item.removeAttribute('aria-current');
                }
            });
        }

        window.addEventListener('scroll', function () {
            if (!ticking) {
                ticking = true;
                window.requestAnimationFrame(updateActive);
            }
        }, { passive: true });
        updateActive();
    })();

    // Progressive WAI-ARIA language tabs for #sdk-examples on /guide
    (function initDocsLangTabs() {
        var section = document.getElementById('sdk-examples');
        if (!section) return;
        var tabBar = section.querySelector('.lang-jump');
        if (!tabBar) return;
        var links = Array.prototype.slice.call(tabBar.querySelectorAll('a[href^="#"]'));
        if (links.length < 2) return;

        var panes = [];
        links.forEach(function (link) {
            var id = (link.getAttribute('href') || '').slice(1);
            var heading = document.getElementById(id);
            if (!heading) return;
            var block = heading.nextElementSibling;
            if (!block) return;
            panes.push({ id: id, label: link.textContent.trim(), heading: heading, block: block });
        });
        if (panes.length !== links.length) return;

        var tablist = document.createElement('div');
        tablist.className = 'lang-tabs';
        tablist.setAttribute('role', 'tablist');
        tablist.setAttribute('aria-label', 'Example client language');

        var tabs = [];
        panes.forEach(function (pane, index) {
            var panel = document.createElement('div');
            panel.className = 'lang-tabpanel';
            panel.id = 'panel-' + pane.id;
            panel.setAttribute('role', 'tabpanel');
            panel.setAttribute('aria-labelledby', 'tab-' + pane.id);
            pane.heading.parentNode.insertBefore(panel, pane.heading);
            panel.appendChild(pane.heading);
            panel.appendChild(pane.block);
            pane.panel = panel;

            var btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'lang-tab';
            btn.id = 'tab-' + pane.id;
            btn.textContent = pane.label;
            btn.setAttribute('role', 'tab');
            btn.setAttribute('aria-controls', panel.id);
            btn.setAttribute('aria-selected', index === 0 ? 'true' : 'false');
            btn.setAttribute('tabindex', index === 0 ? '0' : '-1');
            btn.addEventListener('click', function () { selectPane(index, false); });
            btn.addEventListener('keydown', function (e) {
                if (e.key === 'ArrowRight') {
                    e.preventDefault();
                    selectPane((index + 1) % panes.length, true);
                } else if (e.key === 'ArrowLeft') {
                    e.preventDefault();
                    selectPane((index - 1 + panes.length) % panes.length, true);
                } else if (e.key === 'Home') {
                    e.preventDefault();
                    selectPane(0, true);
                } else if (e.key === 'End') {
                    e.preventDefault();
                    selectPane(panes.length - 1, true);
                }
            });
            tablist.appendChild(btn);
            tabs.push(btn);
        });

        function selectPane(activeIndex, moveFocus) {
            panes.forEach(function (pane, i) {
                var active = i === activeIndex;
                pane.panel.hidden = !active;
                tabs[i].setAttribute('aria-selected', active ? 'true' : 'false');
                tabs[i].setAttribute('tabindex', active ? '0' : '-1');
                tabs[i].classList.toggle('is-active', active);
            });
            if (moveFocus) tabs[activeIndex].focus();
        }

        tabBar.parentNode.replaceChild(tablist, tabBar);

        function syncFromHash() {
            var hash = (window.location.hash || '').slice(1);
            for (var i = 0; i < panes.length; i++) {
                if (panes[i].id === hash) {
                    selectPane(i, false);
                    tablist.scrollIntoView({ block: 'start', behavior: 'instant' });
                    return;
                }
            }
        }

        selectPane(0, false);
        syncFromHash();
        window.addEventListener('hashchange', syncFromHash);
    })();

    // Subtle copyable # permalink anchors on documentation section headings
    (function initSectionPermalinks() {
        var headings = document.querySelectorAll('.docs-section[id] > h2');
        if (!headings.length) return;
        headings.forEach(function (h2) {
            var section = h2.parentElement;
            if (!section || !section.id) return;
            var title = (h2.textContent || '').trim();
            var anchor = document.createElement('button');
            anchor.type = 'button';
            anchor.className = 'heading-permalink';
            anchor.textContent = '#';
            anchor.setAttribute('aria-label', 'Copy link to ' + title);
            h2.appendChild(anchor);
            bindCopyFeedback(anchor, function () {
                return window.location.origin + window.location.pathname + '#' + section.id;
            }, '#', 'Section link');
        });
    })();

    // Subtle reading progress bar on documentation page
    (function initReadingProgress() {
        var docsContent = document.querySelector('.docs-content-new');
        var header = document.getElementById('mettle-header');
        if (!docsContent || !header) return;
        if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

        var bar = document.createElement('div');
        bar.className = 'reading-progress';
        bar.setAttribute('aria-hidden', 'true');
        header.appendChild(bar);

        var ticking = false;
        function syncProgress() {
            ticking = false;
            var scrollable = document.documentElement.scrollHeight - window.innerHeight;
            var ratio = scrollable > 0 ? Math.min(1, Math.max(0, window.scrollY / scrollable)) : 0;
            bar.style.transform = 'scaleX(' + ratio.toFixed(4) + ')';
        }

        window.addEventListener('scroll', function () {
            if (!ticking) {
                ticking = true;
                window.requestAnimationFrame(syncProgress);
            }
        }, { passive: true });
        syncProgress();
    })();

    // Floating back-to-top button for the long /guide documentation page
    (function initBackToTop() {
        if (!document.querySelector('.docs-content-new')) return;
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'back-to-top';
        btn.setAttribute('aria-label', 'Back to top');
        btn.textContent = '\u2191';
        btn.hidden = true;
        document.body.appendChild(btn);

        var ticking = false;
        function syncVisibility() {
            ticking = false;
            btn.hidden = window.scrollY <= 640;
        }
        window.addEventListener('scroll', function () {
            if (!ticking) {
                ticking = true;
                window.requestAnimationFrame(syncVisibility);
            }
        }, { passive: true });
        syncVisibility();

        btn.addEventListener('click', function () {
            var reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            var toggle = document.getElementById('toc-mobile-toggle');
            var target = toggle && toggle.offsetWidth ? toggle : document.querySelector('.toc-item');
            if (target) target.focus({ preventScroll: true });
            window.scrollTo({ top: 0, behavior: reducedMotion ? 'auto' : 'smooth' });
        });
    })();

    // Lightweight single-pass DOM syntax highlighting for /guide code blocks (CSP-safe, preserves textContent)
    (function initCodeSyntaxHighlight() {
        var blocks = document.querySelectorAll('.code-block-new > code');
        if (!blocks.length) return;
        var tokenRe = /(^\$\s|(?:\/\/\s|#(?!\[))[^\n]*|"""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b(?:import|from|def|class|with|as|if|else|elif|for|in|while|break|return|try|except|True|False|None|const|let|var|async|await|new|throw|use|pub|struct|impl|fn|mut|true|false|null|export)\b|\b\d+(?:\.\d+)?\b)/gm;

        blocks.forEach(function (codeEl) {
            var source = codeEl.textContent || '';
            if (!source) return;
            var frag = document.createDocumentFragment();
            var last = 0;
            var match;
            tokenRe.lastIndex = 0;
            while ((match = tokenRe.exec(source)) !== null) {
                if (match.index > last) {
                    frag.appendChild(document.createTextNode(source.slice(last, match.index)));
                }
                var tok = match[0];
                var span = document.createElement('span');
                var first = tok.charAt(0);
                if (first === '$') {
                    span.className = 'tok-prompt';
                } else if (first === '#' || (first === '/' && tok.charAt(1) === '/')) {
                    span.className = 'tok-comment';
                } else if (first === '"' || first === "'") {
                    var trailing = source.slice(tokenRe.lastIndex);
                    span.className = (first === '"' && /^\s*:/.test(trailing)) ? 'tok-key' : 'tok-string';
                } else if (first >= '0' && first <= '9') {
                    span.className = 'tok-number';
                } else {
                    span.className = 'tok-keyword';
                }
                span.textContent = tok;
                frag.appendChild(span);
                last = tokenRe.lastIndex;
            }
            if (last < source.length) {
                frag.appendChild(document.createTextNode(source.slice(last)));
            }
            codeEl.replaceChildren(frag);
        });
    })();

    // Copy helper for code blocks on /guide
    (function initCodeCopyButtons() {
        function showDirection(block) {
            var remaining = block.scrollWidth - block.clientWidth;
            var wrapper = block.parentElement;
            if (remaining <= 1) {
                wrapper.removeAttribute('data-scroll');
                return;
            }
            var direction = block.scrollLeft <= 1 ? 'Scroll →' :
                block.scrollLeft >= remaining - 1 ? '← Scroll' : '← Scroll →';
            if (wrapper.dataset.scroll !== direction) wrapper.dataset.scroll = direction;
        }
        var sizes = typeof ResizeObserver === 'function' && new ResizeObserver(function (entries) {
            entries.forEach(function (entry) { showDirection(entry.target); });
        });
        document.querySelectorAll('.code-block-new').forEach(function (block) {
            if (block.parentElement && block.parentElement.classList.contains('code-block-wrapper')) return;
            var wrapper = document.createElement('div');
            wrapper.className = 'code-block-wrapper';
            block.parentNode.insertBefore(wrapper, block);
            wrapper.appendChild(block);
            if (sizes) sizes.observe(block);
            block.addEventListener('scroll', function () { showDirection(block); }, { passive: true });
            document.fonts.ready.then(function () { showDirection(block); });

            var btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'copy-code-btn';
            btn.textContent = 'Copy';
            btn.setAttribute('aria-label', 'Copy code snippet');
            wrapper.appendChild(btn);

            bindCopyFeedback(btn, function () {
                var codeEl = block.querySelector('code');
                return cleanShellSnippet(codeEl ? codeEl.textContent : block.textContent);
            }, 'Copy', 'Code snippet');
        });
    })();
})();
