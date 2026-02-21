/**
 * TypeScript declarations for @tci-tools/captcha-solver-client
 */

export interface SolveResult {
  /** Persian digits (e.g. '۳۵۱۹') */
  digits: string;
  /** ASCII digits (e.g. '3519') */
  digits_ascii: string;
  /** Confidence score 0.0-1.0 */
  confidence: number;
  /** Recognition method used */
  method: 'crnn' | 'template' | 'failed';
  /** Whether solved with sufficient confidence */
  success: boolean;
}

export interface SolveOptions {
  /** Expected digit count (5-7). Auto-detected if not provided. */
  nDigits?: number;
  /** Proxy URL (socks5://, http://) for server-side fetching */
  proxy?: string;
}

export interface ClientOptions {
  /** Request timeout in milliseconds (default: 15000) */
  timeout?: number;
  /** Additional HTTP headers */
  headers?: Record<string, string>;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  template_counts: Record<string, number>;
  total_templates: number;
}

export interface AddTemplateOptions {
  /** Total digits in the captcha */
  nDigits?: number;
  /** Position of the digit to extract (0-based, default: 0) */
  digitIndex?: number;
}

export interface AddTemplateResponse {
  status: string;
  digit: string;
  saved_to: string;
}

export declare class CaptchaSolverClient {
  /**
   * Create a new captcha solver client.
   * @param baseUrl - Base URL of the solver API (default: 'http://localhost:8080')
   * @param options - Client options
   */
  constructor(baseUrl?: string, options?: ClientOptions);

  /**
   * Solve a captcha from image bytes/buffer.
   */
  solve(
    imageData: Buffer | Uint8Array | ArrayBuffer,
    options?: SolveOptions
  ): Promise<SolveResult>;

  /**
   * Solve a captcha by fetching it from a URL (server-side).
   * The API server fetches the image, optionally via a proxy.
   */
  solveFromUrl(url: string, options?: SolveOptions): Promise<SolveResult>;

  /**
   * Add a digit template to the server's template library.
   */
  addTemplate(
    digitChar: string,
    imageData: Buffer | Uint8Array,
    options?: AddTemplateOptions
  ): Promise<AddTemplateResponse>;

  /**
   * Check the health/status of the solver API.
   */
  health(): Promise<HealthResponse>;
}

/**
 * Convenience function to solve a captcha from URL.
 */
export declare function solve(
  captchaUrl: string,
  options?: SolveOptions & { apiUrl?: string }
): Promise<SolveResult>;

export default CaptchaSolverClient;
