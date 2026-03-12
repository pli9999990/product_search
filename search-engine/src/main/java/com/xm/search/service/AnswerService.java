package com.xm.search.service;

import com.xm.search.model.AnswerResponse;
import com.xm.search.model.SearchRequest;
import com.xm.search.model.SearchResponse;
import com.xm.search.model.SearchResult;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import java.util.List;

/**
 * Orchestrates the answer_from_query flow:
 *  1. Embed query + search Qdrant for top-K results (via SearchService)
 *  2. Build a grounded prompt containing the query + product context
 *  3. Call Ollama (Llama 3 70B) to synthesise a natural-language answer
 *  4. Return the answer + the top-K results as references
 */
@Service
public class AnswerService {

    private static final Logger log = LoggerFactory.getLogger(AnswerService.class);

    private final SearchService searchService;
    private final OllamaService ollamaService;

    public AnswerService(SearchService searchService, OllamaService ollamaService) {
        this.searchService = searchService;
        this.ollamaService = ollamaService;
    }

    public AnswerResponse answer(SearchRequest request) {
        long start = System.currentTimeMillis();

        // Step 1 – retrieve top-K products from Qdrant
        SearchResponse searchResponse = searchService.search(request);
        List<SearchResult> references = searchResponse.getResults();
        log.info("Retrieved {} references for query '{}'", references.size(), request.getQuery());

        // Step 2 – build grounded prompt
        String prompt = buildPrompt(request.getQuery(), references);

        // Step 3 – synthesise answer via Ollama
        String answer = ollamaService.generate(prompt);
        log.info("Generated answer for '{}' ({} chars)", request.getQuery(), answer.length());

        long latency = System.currentTimeMillis() - start;
        return new AnswerResponse(request.getQuery(), answer, references, references.size(), latency);
    }

    // -------------------------------------------------------------------------

    private String buildPrompt(String query, List<SearchResult> results) {
        StringBuilder sb = new StringBuilder();
        sb.append("You are a knowledgeable product search assistant for an e-commerce platform.\n");
        sb.append("A customer has searched for: \"").append(query).append("\"\n\n");
        sb.append("The following ").append(results.size())
          .append(" products were retrieved from the product catalogue, ranked by relevance:\n\n");

        for (int i = 0; i < results.size(); i++) {
            SearchResult r = results.get(i);
            sb.append("[").append(i + 1).append("] ")
              .append(r.getTitle());
            if (!r.getBrand().isEmpty()) {
                sb.append(" by ").append(r.getBrand());
            }
            sb.append("\n");
            if (!r.getFinalPrice().isEmpty()) {
                sb.append("    Price       : $").append(r.getFinalPrice()).append("\n");
            }
            if (r.getRating() > 0) {
                sb.append("    Rating      : ").append(r.getRating())
                  .append("/5 (").append(r.getReviewsCount()).append(" reviews)\n");
            }
            if (!r.getAvailability().isEmpty()) {
                sb.append("    Availability: ").append(r.getAvailability()).append("\n");
            }
            if (!r.getFeatures().isEmpty()) {
                String features = r.getFeatures().length() > 300
                    ? r.getFeatures().substring(0, 300) + "..."
                    : r.getFeatures();
                sb.append("    Features    : ").append(features).append("\n");
            }
            sb.append("    Score       : ").append(String.format("%.4f", r.getRelevanceScore())).append("\n");
            sb.append("\n");
        }

        sb.append("Based only on the products listed above, write a helpful and concise answer to the customer's query.\n");
        sb.append("- Recommend the most suitable products and explain why they match the query.\n");
        sb.append("- Reference each product by its number (e.g. [1], [2]) and name.\n");
        sb.append("- If none of the products are a good match, say so honestly.\n");
        sb.append("- Keep the answer under 200 words.\n\n");
        sb.append("Answer:");

        return sb.toString();
    }
}
