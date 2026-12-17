// Types for the generated src/validators.js.
export interface ValidationError {
  instancePath: string;
  message?: string;
}
export interface Validator {
  (data: unknown): boolean;
  errors?: ValidationError[] | null;
}
export const validateManifest: Validator;
export const validateModel: Validator;
export const validateTokens: Validator;
export const validateEvents: Validator;
export const validateTensorIndex: Validator;
export const validateStats: Validator;
export const validateChecksums: Validator;
export const validateNatlasMap: Validator;
