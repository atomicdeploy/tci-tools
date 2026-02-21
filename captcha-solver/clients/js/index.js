/**
 * TCI Captcha Solver - Node.js Client
 *
 * Communicates with the Python captcha solver REST API.
 * Can also run fully in-browser using the browser bundle.
 *
 * @example
 * // Node.js usage
 * const { CaptchaSolverClient } = require('@tci-tools/captcha-solver-client');
 * const client = new CaptchaSolverClient('http://localhost:8080');
 *
 * // Solve from URL (server-side proxy)
 * const result = await client.solveFromUrl(
 *   'https://internet.tci.ir/panel/captcha/',
 *   { proxy: 'socks5://127.0.0.1:1081' }
 * );
 * console.log(result.digits_ascii); // e.g. '351927'
 *
 * // Solve from buffer
 * const imageBuffer = fs.readFileSync('captcha.jpg');
 * const result2 = await client.solve(imageBuffer);
 */

'use strict';

// ─── Detect environment ────────────────────────────────────────────────────

const isBrowser = typeof window !== 'undefined' && typeof window.document !== 'undefined';

/**
 * Fetch implementation:
 * - In Node.js >=18: uses built-in fetch
 * - In Node.js <18: requires node-fetch
 * - In browser: uses window.fetch
 */
async function getFetch() {
  if (isBrowser) return window.fetch.bind(window);
  if (typeof globalThis.fetch === 'function') return globalThis.fetch;
  // Node < 18: dynamic import of node-fetch
  const { default: fetch } = await import('node-fetch');
  return fetch;
}

// ─── Types / JSDoc ────────────────────────────────────────────────────────

/**
 * @typedef {Object} SolveResult
 * @property {string} digits        - Persian digits (e.g. '۳۵۱۹')
 * @property {string} digits_ascii  - ASCII digits (e.g. '3519')
 * @property {number} confidence    - 0.0 to 1.0
 * @property {string} method        - 'crnn', 'template', or 'failed'
 * @property {boolean} success      - Whether solved with sufficient confidence
 */

/**
 * @typedef {Object} SolveOptions
 * @property {number} [nDigits]     - Expected digit count (5-7), auto-detected if omitted
 * @property {string} [proxy]       - Proxy URL (only used by server for /solve/url)
 */

// ─── Client class ──────────────────────────────────────────────────────────

class CaptchaSolverClient {
  /**
   * Create a new captcha solver client.
   *
   * @param {string} [baseUrl='http://localhost:8080'] - URL of the solver API
   * @param {object} [options]
   * @param {number} [options.timeout=15000] - Request timeout in milliseconds
   * @param {Object} [options.headers]       - Additional HTTP headers
   */
  constructor(baseUrl = 'http://localhost:8080', options = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this.timeout = options.timeout || 15000;
    this.headers = options.headers || {};
  }

  /**
   * Internal: make a JSON POST request to the API.
   * @private
   */
  async _post(endpoint, body) {
    const fetch = await getFetch();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeout);

    try {
      const resp = await fetch(`${this.baseUrl}${endpoint}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...this.headers,
        },
        body: JSON.stringify(body),
        signal: controller.signal,
      });

      if (!resp.ok) {
        const errorBody = await resp.text();
        throw new Error(`API error ${resp.status}: ${errorBody}`);
      }

      return resp.json();
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Solve a captcha from image bytes/buffer.
   *
   * @param {Buffer|Uint8Array|ArrayBuffer} imageData - Raw image bytes
   * @param {SolveOptions} [options]
   * @returns {Promise<SolveResult>}
   */
  async solve(imageData, options = {}) {
    const bytes = imageData instanceof ArrayBuffer
      ? new Uint8Array(imageData)
      : imageData;

    let base64;
    if (isBrowser) {
      // Browser: use btoa
      const binaryStr = Array.from(bytes).map(b => String.fromCharCode(b)).join('');
      base64 = btoa(binaryStr);
    } else {
      // Node.js: use Buffer
      base64 = Buffer.from(bytes).toString('base64');
    }

    return this._post('/solve', {
      image: base64,
      n_digits: options.nDigits || null,
    });
  }

  /**
   * Solve a captcha by fetching it from a URL (server-side).
   *
   * The API server fetches the image using the specified proxy.
   *
   * @param {string} url - URL of the captcha image
   * @param {SolveOptions & { proxy?: string }} [options]
   * @returns {Promise<SolveResult>}
   */
  async solveFromUrl(url, options = {}) {
    return this._post('/solve/url', {
      url,
      proxy: options.proxy || null,
      n_digits: options.nDigits || null,
    });
  }

  /**
   * Add a digit template to the server's template library.
   *
   * Call this when you know the correct answer for a captcha, to help
   * the template matching engine improve over time.
   *
   * @param {string} digitChar - Correct ASCII digit ('0'-'9')
   * @param {Buffer|Uint8Array} imageData - The full captcha image
   * @param {object} [options]
   * @param {number} [options.nDigits]    - Total digits in the captcha
   * @param {number} [options.digitIndex] - Position of the digit (0-based)
   * @returns {Promise<{ status: string, digit: string, saved_to: string }>}
   */
  async addTemplate(digitChar, imageData, options = {}) {
    const bytes = imageData instanceof ArrayBuffer
      ? new Uint8Array(imageData)
      : imageData;

    const base64 = isBrowser
      ? btoa(Array.from(bytes).map(b => String.fromCharCode(b)).join(''))
      : Buffer.from(bytes).toString('base64');

    return this._post(`/templates/${digitChar}`, {
      image: base64,
      n_digits: options.nDigits || null,
      digit_index: options.digitIndex || 0,
    });
  }

  /**
   * Check the health/status of the solver API.
   *
   * @returns {Promise<{ status: string, model_loaded: boolean, total_templates: number }>}
   */
  async health() {
    const fetch = await getFetch();
    const resp = await fetch(`${this.baseUrl}/health`);
    if (!resp.ok) throw new Error(`Health check failed: ${resp.status}`);
    return resp.json();
  }
}

// ─── Convenience: standalone solve function ───────────────────────────────

/**
 * Solve a TCI captcha by fetching it from a URL.
 *
 * Convenience wrapper around CaptchaSolverClient.
 *
 * @param {string} captchaUrl - URL of the captcha (e.g. 'https://internet.tci.ir/panel/captcha/')
 * @param {object} [options]
 * @param {string} [options.apiUrl]    - Solver API URL (default: 'http://localhost:8080')
 * @param {string} [options.proxy]     - SOCKS/HTTP proxy for the server to use
 * @param {number} [options.nDigits]   - Expected digit count
 * @returns {Promise<SolveResult>}
 *
 * @example
 * const { solve } = require('@tci-tools/captcha-solver-client');
 * const result = await solve('https://internet.tci.ir/panel/captcha/', {
 *   proxy: 'socks5://127.0.0.1:1081'
 * });
 * console.log(result.digits_ascii); // '351927'
 */
async function solve(captchaUrl, options = {}) {
  const client = new CaptchaSolverClient(options.apiUrl || 'http://localhost:8080');
  return client.solveFromUrl(captchaUrl, options);
}

// ─── Exports ──────────────────────────────────────────────────────────────

module.exports = { CaptchaSolverClient, solve };
module.exports.default = CaptchaSolverClient;
