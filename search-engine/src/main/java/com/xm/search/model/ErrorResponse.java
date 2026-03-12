package com.xm.search.model;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

/**
 * Uniform error envelope returned by GlobalExceptionHandler.
 * Replaces Spring 6's ProblemDetail (not available in Spring Boot 2.x).
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
public class ErrorResponse {

    private int status;
    private String error;
    private String message;
}
