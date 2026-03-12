package com.xm.search.model;

import lombok.Data;
import lombok.NoArgsConstructor;
import lombok.AllArgsConstructor;

import javax.validation.constraints.Max;
import javax.validation.constraints.Min;
import javax.validation.constraints.NotBlank;

/**
 * POST /api/search request body.
 *
 * Example JSON:
 * {
 *   "query":         "running shoes for men",
 *   "topK":          10,
 *   "minScore":      0.0,
 *   "categoryFilter": "Clothing, Shoes & Jewelry"
 * }
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
public class SearchRequest {

    @NotBlank(message = "query must not be blank")
    private String query;

    @Min(1) @Max(100)
    private Integer topK = 10;

    private Double minScore = 0.0;

    /** Optional: filter results to a specific root_category (first element of the categories array),
     *  e.g. "Clothing, Shoes & Jewelry" or "Tools & Home Improvement" */
    private String categoryFilter;
}
