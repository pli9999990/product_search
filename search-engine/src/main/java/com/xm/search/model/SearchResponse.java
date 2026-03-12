package com.xm.search.model;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.List;

/**
 * Envelope returned by POST /api/search.
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
public class SearchResponse {

    private String query;
    private int totalResults;
    private long latencyMs;
    private List<SearchResult> results;
}
