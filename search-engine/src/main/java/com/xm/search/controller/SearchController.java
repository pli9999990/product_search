package com.xm.search.controller;

import com.xm.search.model.AnswerResponse;
import com.xm.search.model.SearchRequest;
import com.xm.search.model.SearchResponse;
import com.xm.search.service.AnswerService;
import com.xm.search.service.SearchService;
import javax.validation.Valid;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

/**
 * POST /api/search            – vector search, returns top-K products
 * POST /api/answer_from_query – vector search + Ollama synthesis, returns answer + references
 * GET  /api/ping              – health check
 */
@RestController
@RequestMapping("/api")
public class SearchController {

    private final SearchService searchService;
    private final AnswerService answerService;

    public SearchController(SearchService searchService, AnswerService answerService) {
        this.searchService = searchService;
        this.answerService = answerService;
    }

    @PostMapping("/search")
    public ResponseEntity<SearchResponse> search(@Valid @RequestBody SearchRequest request) {
        return ResponseEntity.ok(searchService.search(request));
    }

    /**
     * Retrieves top-K products from Qdrant then asks Llama 3 70B (via Ollama)
     * to synthesise a natural-language answer grounded in those results.
     *
     * Example curl:
     *   curl -X POST http://localhost:8080/api/answer_from_query \
     *        -H 'Content-Type: application/json' \
     *        -d '{"query": "best running shoes for flat feet", "topK": 5}'
     */
    @PostMapping("/answer_from_query")
    public ResponseEntity<AnswerResponse> answerFromQuery(@Valid @RequestBody SearchRequest request) {
        return ResponseEntity.ok(answerService.answer(request));
    }

    /** Simple health / smoke-test endpoint */
    @GetMapping("/ping")
    public ResponseEntity<String> ping() {
        return ResponseEntity.ok("pong");
    }
}
