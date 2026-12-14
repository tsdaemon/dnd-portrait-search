// Navigation and formatting for all the pages
for (const link of document.querySelectorAll("nav a")) {
  if (link.getAttribute("href") === location.pathname) link.setAttribute("aria-current", "page");
}

const byId = name => document.getElementById(name);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

const secondsBetween = (from, to) => Math.max(0, Math.round((new Date(to) - new Date(from)) / 1000));

function formatDuration(seconds) {
  const value = Math.round(seconds);
  if (value < 60) return `${value} s`;
  if (value < 3600) return `${Math.floor(value / 60)} min ${value % 60} s`;
  return `${Math.floor(value / 3600)} h ${Math.round(value % 3600 / 60)} min`;
}

// One bar from the request to the result. It is updated in place, so it moves smoothly and never goes back
class JobProgress {
  static active = new Set();

  constructor(job) {
    this.created = new Date(job.created).getTime();
    this.fraction = 0;
    this.node = element("div", "job-progress");
    this.reason = element("span");
    this.time = element("span", "muted");
    const text = element("div", "job-progress-text");
    text.append(this.reason, this.time);
    this.bar = element("progress");
    this.bar.max = 1;
    this.bar.value = 0;
    this.node.append(text, this.bar);
    JobProgress.active.add(this);
  }

  // State is an answer of the site: the queue, seconds left for every job, and the worker
  update(job, { queue, left_seconds: left, worker, is_worker_alive: isAlive }) {
    const ahead = queue.indexOf(job.id);
    this.isWaiting = !isAlive;
    this.readyAt = Date.now() + left[job.id] * 1000;
    if (!isAlive) this.reason.textContent = 'The worker is not running, start it with "task dev"';
    else if (job.status === "running") this.reason.textContent = job.kind === "edit" ? "Changing" : "Animating";
    else if (ahead > 0) this.reason.textContent = `In the queue, ${ahead} ahead`;
    else this.reason.textContent = "Loading the model";
    this.tick();
  }

  tick() {
    if (this.isWaiting) {
      this.time.textContent = "";
      return;
    }
    const left = (this.readyAt - Date.now()) / 1000;
    const elapsed = (Date.now() - this.created) / 1000;
    this.time.textContent = left > 1 ? `about ${formatDuration(left)} left` : "almost ready";
    this.fraction = Math.max(this.fraction, Math.min(0.97, elapsed / (elapsed + Math.max(left, 0))));
    this.bar.value = this.fraction;
  }
}

setInterval(() => {
  for (const progress of JobProgress.active) {
    if (progress.node.isConnected) progress.tick();
    else JobProgress.active.delete(progress);
  }
}, 1000);
