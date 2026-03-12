package com.xm.search.model;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.List;

/**
 * Response returned by POST /api/answer_from_query.
 *
 * Contains the synthesised natural-language answer from Ollama
 * plus the top-K Qdrant results that were used as context (references).
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
public class AnswerResponse {

    private String query;

    /** Natural-language answer synthesised by Llama 3 70B via Ollama. */
    private String answer;

    /** Top-K vector search results used as context for the answer. */
    private List<SearchResult> references;

    private int totalReferences;
    private long latencyMs;
}
